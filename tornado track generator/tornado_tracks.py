"""Tornado track generator: an OARHT run's updraft-helicity (UH) tracks turned into estimated tornado tracks
rated on the (E)F scale, drawn on one map like the Tornado Archive's data explorer.

    python tornado_tracks.py [run folder | state.json] [--out file.html] [--no-open]

With no run given, the newest run in ../output/runs that recorded UH points.  Writes output/<run id>.html
(only the map: pan with the mouse, zoom with the wheel, hover a track for its details) and opens it.

Input: the run's state.json "uh_points" (OARHT sim.UH_POINT_EVERY, products.uh_points): every model minute, each
storm's 2-5 km UH maximum with the 0-3 km UH and the lowest-level wind around it.  The method is in README.md.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import sys
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OARHT = HERE.parent
sys.path.insert(0, str(OARHT))
sys.path.insert(0, str(HERE))

import places  # noqa: E402
import survey  # noqa: E402

# --------------------------------------------------------------------------------------------- the method
# Two sources, each tornado drawn once (tests/experiment.py scores the balance on the saved runs):
#  1. The model's own tornadoes (state.json "tornado_tracks": OARHT's radar-signature detector, which follows one
#     vortex from touchdown to lift-off and rates it from the radar's Vrot, the debris signature and the wind,
#     radar.ef_estimate): their start, end, path and EF as they are.
#  2. UH-only tornadoes: low-level rotation surges the model's radar did not see.  How big UH gets differs a lot
#     from run to run, so they are held to the run's own tornadoes (UH_ONLY_LEVEL x their median 0-3 km UH), and
#     rated no higher than UH_ONLY_MAX_RATING: a strong tornado is one the radar would have seen.
# Thresholds for a 1 km grid; others scale by (1 km / dx) ** GRID_EXP: UH falls on coarser grids, which resolve
# the mesocyclone's updraft and spin more weakly.
GRID_EXP = 0.5
TOR_UH03 = 100.0           # m2/s2 of 0-3 km UH at least (a run with no tornadoes of its own: the only level) ...
TOR_UH25 = 75.0            # ... under a mid-level mesocyclone of this 2-5 km UH ...
SURGE = 1.25               # ... starting when the 0-3 km UH surges this far above the storm's own BASE_SPAN median:
BASE_SPAN = 1800.0         # a supercell's mesocyclone lasts hours, its tornadoes come in cycles as it surges
UH_ONLY_LEVEL = 0.7        # a UH-only tornado starts at this share of the run's own tornadoes' 0-3 km UH ...
UH_ONLY_KEEP = 0.6         # ... and lasts while the UH stays above this share of that start level and
                           # above the storm's median from before the tornado
UH_ONLY_MAX_RATING = "(E)F1"
UH_ONLY_MIN_MINUTES = 2.0  # shorter UH-only blips are left out
# (E)F rating of a UH-only tornado by the 0-3 km UH it reached (the rating's lower bound, EF0 .. EF5) ...
EF_UH03 = (100.0, 250.0, 400.0, 550.0, 750.0, 1000.0)
# ... or by the model's own lowest-level wind, at the (E)F scale's 3-s gust (65, 86, 111, 136, 166, 201 mph)
EF_WIND = (29.1, 38.4, 49.6, 60.8, 74.2, 89.9)
MIN_AGE = 1200.0           # s: no UH-only tornado in a storm's first 20 min (its start's push is still lifting it)
GAP = 2                    # missed samples a UH-only tornado may skip and still be one
MERGE = 300.0              # s: two UH-only tornadoes of one storm this close are one
LINK_SPEED = 35.0          # m/s: a storm's point moves at most this far between samples ...
LINK_SLACK = 6000.0        # ... plus this (the maximum hops between grid cells)
LINK_GAP = 180.0           # s a storm's track may miss before it ends ...
STITCH_GAP = 600.0         # ... but one that comes back within this, where its motion took it, is the same storm
STITCH_DIST = 8000.0       # m from there (plus a quarter of LINK_SPEED x the gap)
MODEL_MIN_MINUTES = 1.0    # the model's own tornadoes shorter than this are left out
MATCH_DIST = 15000.0       # m: UH points this near the model's tornado at the same time ...
MATCH_SLACK = 60.0         # ... (s; its points come every 30 s, the UH points every 60 s) are that tornado

RATINGS = ("(E)FU", "(E)F0", "(E)F1", "(E)F2", "(E)F3", "(E)F4", "(E)F5")
COLORS = {"(E)FU": "#333333", "(E)F0": "#00ccaa", "(E)F1": "#0768df", "(E)F2": "#dbb40c",
          "(E)F3": "#f97306", "(E)F4": "#e50000", "(E)F5": "#960056"}
COMPASS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


@dataclass
class Track:
    """One storm's UH track: points (t, x, y, uh25, uh03, wind)."""
    pts: list = field(default_factory=list)

    @property
    def last(self):
        return self.pts[-1]


@dataclass
class Tornado:
    pts: list                      # (t, x, y, uh25, uh03, wind) along it
    rating: str
    storm: int                     # its storm's number (0: not on a UH track)
    model: dict | None = None      # the model's own record of it (tornado_tracks), None for a UH-only one
    nth: int = 1                   # its storm's first, second, ... tornado
    of: int = 1                    # how many tornadoes its storm made
    after: float | None = None     # s since its storm's previous tornado lifted (None: its first)
    before: tuple | None = None    # a brief precursor: (wording index, the storm's strong tornado that followed)
    true_rating: str = ""          # the rating of its true (model) peak; ``rating`` is the survey's (survey.py)
    widths: list = field(default_factory=list)     # yd at each point of path()
    dis: list = field(default_factory=list)        # its survey's damage indicators (survey.survey)

    def path(self) -> list:
        """km: the model's vortex positions (already smoothed by OARHT), or a smooth curve through the UH maxima."""
        if self.model is not None:
            return [[round(p[1] / 1000.0, 2), round(p[2] / 1000.0, 2)] for p in self.pts]
        return smooth_path(self.pts)

    def summary(self, start_ms: float | None, towns=()) -> dict:
        a = np.asarray(self.pts, dtype=float)
        p = np.asarray(self.path(), dtype=float) * 1000.0
        towns = _near_track(towns, p)
        length = float(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum()) if len(p) > 1 else 0.0
        at = lambda t, fmt: (None if start_ms is None else (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
                             + dt.timedelta(milliseconds=start_ms + 1000.0 * t)).strftime(fmt))
        clock = lambda t: at(t, "%H:%MZ")
        when = at(a[0, 0], "%Y-%m-%d %H:%MZ")
        mins = round((a[-1, 0] - a[0, 0]) / 60.0 + 1.0)
        m = self.model or {}
        wind = max(float(a[:, 5].max()), float(m.get("wind") or 0.0))
        out = {"rating": self.rating, "storm": self.storm, "start": when, "t0": float(a[0, 0]), "minutes": mins,
               "miles": round(length / 1609.344, 1), "uh03": round(float(a[:, 4].max())),
               "uh25": round(float(a[:, 3].max())), "wind_mph": round(wind * 2.23694),
               "source": "model" if self.model is not None else "uh"}
        out["from"], out["to"] = _place(p[0, 0], p[0, 1], towns), _place(p[-1, 0], p[-1, 1], towns)
        out["end"] = clock(a[-1, 0])
        out["true_rating"] = self.true_rating or self.rating
        out["width_yd"] = [round(float(w)) for w in self.widths] or [0] * len(p)
        names = _places([d["x"] for d in self.dis], [d["y"] for d in self.dis], towns) if self.dis else []
        out["dis"] = [dict(d, place=n, x=round(d["x"] / 1000.0, 3), y=round(d["y"] / 1000.0, 3), time=clock(d["t"]))
                      for d, n in zip(self.dis, names)]
        out["text"] = describe(self, out, p, clock, towns)
        return out


PLACE_REACH = 64000.0      # m: a town (or CDP) this near names a point ...
HAMLET_REACH = 5000.0      # ... and a hamlet only this near, and nearer than any town


def _places(xs, ys, towns) -> list[str]:
    """'6 mi SW of Chickasha, OK' for each point: 'in <town>' inside a town's radius (survey.py's), else the
    nearest town or CDP within PLACE_REACH, or a hamlet within HAMLET_REACH that is nearer still; '' with none.
    towns: (x, y, name, state, kind[, pop])."""
    xs, ys = np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float))
    out = [""] * len(xs)
    if not towns or not len(xs):
        return out
    tx = np.fromiter((t[0] for t in towns), float, len(towns))
    ty = np.fromiter((t[1] for t in towns), float, len(towns))
    keep = np.nonzero((tx >= xs.min() - PLACE_REACH) & (tx <= xs.max() + PLACE_REACH)
                      & (ty >= ys.min() - PLACE_REACH) & (ty <= ys.max() + PLACE_REACH))[0]
    if not len(keep):
        return out
    near = [towns[k] for k in keep]
    tx, ty = tx[keep], ty[keep]
    hamlet = np.array([t[4] == "hamlet" for t in near])
    pop = np.array([float(t[5]) if len(t) > 5 else 0.0 for t in near])
    radius = np.where(hamlet | (pop <= 0), 0.0, 1000.0 * np.maximum(
        survey.TOWN_MIN_KM, survey.TOWN_RADIUS_KM * (np.maximum(pop, 1.0) / 1000.0) ** survey.TOWN_RADIUS_EXP))
    for c in range(0, len(xs), 64):                 # in chunks: points x places stays small
        px, py = xs[c:c + 64], ys[c:c + 64]
        d = np.hypot(px[:, None] - tx[None, :], py[:, None] - ty[None, :])
        within = np.where(radius[None, :] > 0, d / np.where(radius > 0, radius, 1.0)[None, :], np.inf)
        d = np.where(hamlet[None, :], np.where(d <= HAMLET_REACH, d, np.inf),
                     np.where(d <= PLACE_REACH, d, np.inf))
        for j, (x, y) in enumerate(zip(px, py)):
            k = int(np.argmin(within[j]))
            if within[j, k] <= 1.0:
                out[c + j] = f"in {near[k][2]}, {near[k][3]}"
                continue
            k = int(np.argmin(d[j]))
            if not np.isfinite(d[j, k]):
                continue
            name, state, mi = near[k][2], near[k][3], d[j, k] / 1609.344
            if mi < 1.0:
                out[c + j] = f"in {name}, {state}"
                continue
            bearing = math.degrees(math.atan2(x - tx[k], y - ty[k])) % 360.0
            out[c + j] = f"{mi:.0f} mi {COMPASS[int(bearing / 22.5 + 0.5) % 16]} of {name}, {state}"
    return out


def _near_track(towns, path_m) -> list:
    """The places that can name a point of this track (within PLACE_REACH of its extent)."""
    if not towns:
        return []
    lo, hi = path_m.min(axis=0) - PLACE_REACH, path_m.max(axis=0) + PLACE_REACH
    return [t for t in towns if lo[0] <= t[0] <= hi[0] and lo[1] <= t[1] <= hi[1]]


def _place(x, y, towns) -> str:
    """'6 mi SW of Chickasha, OK' (see _places), or '' without one."""
    return _places([x], [y], towns)[0]


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# The descriptions' wording, picked per tornado (seeded by the tornado: a map made again reads the same).  An
# account follows the tornado through its life -- touchdown and first look, growth, peak, decay and lift-off --
# then what its winds do and what its rating rests on.
OPEN = ("This {kind} tornado touched down{where}{when}", "The {kind} tornado formed{where}{when}",
        "A {kind} tornado developed{where}{when}", "This {kind} tornado began{where}{when}",
        "The {kind} tornado first touched down{where}{when}")
CYCLED = ("Soon after the storm's previous tornado lifted, ", "As the storm's earlier tornado was dying, ",
          "Minutes after the storm's last tornado, ")
MOVED = ("moved {head} at {mph} mph", "tracked {head} at {mph} mph", "headed {head} at {mph} mph",
         "traveled {head} at about {mph} mph")
FAST = ("raced {head} at {mph} mph", "sped {head} at {mph} mph", "moved quickly {head} at {mph} mph")
BRIEF = ("and lifted within a minute.", "and was gone within a minute.", "and lasted under a minute.")
GROW = ("Over the next {grow} min it strengthened from {e0} to {peak}, growing into {shape}{debris}, and reached "
        "its peak {where}{when}.",
        "It strengthened from {e0} to {peak} over the next {grow} min as it widened into {shape}{debris}, peaking "
        "{where}{when}.",
        "During the next {grow} min it strengthened from {e0} to {peak}, becoming {shape}{debris}; it was at its "
        "most intense {where}{when}.")
QUICK = ("It quickly became {shape}{debris}, reaching {peak} {where}{when}.",
         "Almost at once it was {shape}{debris}, at {peak} {where}{when}.")
HELD = ("It stayed at {strong} or stronger for about {held} min{towns}.",
        "It held {strong} strength or more for about {held} min{towns}.")
GREW = ("It grew into {shape}{debris}{towns}.", "It soon became {shape}{debris}{towns}.")
TOWNS = (", passing near {t}", ", crossing the {t} area{s}", ", its path running close to {t}")
# participle clauses for how a long tornado ended, and the closing sentences around them
SHAPE_DEATH = ("roping out", "shrinking to a thin, contorted rope", "narrowing into a rope as it occluded",
               "thinning and snaking away into a rope", "shrinking back into the cloud",
               "stretching into a long, twisting rope", "breaking up into ragged fragments of cloud",
               "becoming a faint, tilted rope", "dissolving into a swirl of dust", "fading behind a curtain of rain")
END = ("It then weakened to {e1}, {death}, and lifted{where}{when} after {minutes} min and {miles} mi.",
       "Weakening to {e1} and {death}, it lifted{where}{when}, {minutes} min and {miles} mi after touching down.")
FADE = ("Near the end it began to fade, {death}, and lifted{where}{when} after {minutes} min and {miles} mi.",
        "At last, {death}, it lifted{where}{when}, {minutes} min and {miles} mi after touching down.")
RADAR = ("The model's radar followed it from touchdown to lift-off: {bits}.",
         "The model's radar tracked it the whole way: {bits}.", "It was on the model's radar throughout: {bits}.")
RATED = ("Those put its winds at {r}.", "Those give it {r} winds.", "{r} winds on that evidence.")
# the survey (survey.py): what it found against the model's true strength
SURVEYED = ("The survey found {r} damage{at}.", "The damage survey rated it {r}{at}.")
SURVEY_LOWER = ("The model's winds reached {true}; the survey found {r} damage{at}.",
                "Its winds reached {true} in the model, but the worst damage the survey found was {r}{at}.")
SURVEY_LOWER_UH = ("Its estimated strength was {true}; the survey found {r} damage{at}.",
                   "Estimated at {true}, it left damage the survey rated {r}{at}.")
SURVEY_NONE_UH = ("Its estimated strength was {true}, but it hit nothing that could be rated.",)
SURVEY_NONE = ("The model's winds reached {true}, but it hit nothing that could be rated.",
               "It reached {true} in the model, but crossed nothing a survey could rate.")
UH_ONLY = ("It was not seen on the model's radar: it is estimated from a surge in the storm's low-level rotation "
           "(0-3 km UH {uh} m²/s²), so rated no higher than {cap}.",
           "The model's radar did not see it; the storm's low-level rotation surged (0-3 km UH {uh} m²/s²) and it is "
           "estimated from that alone, so {cap} at most.",
           "It was not on the model's radar: it is inferred from the storm's low-level rotation spinning up (0-3 km "
           "UH {uh} m²/s²), and rated {cap} at most for that.")
STORM = ("It was the {n} of storm {s}'s {of} tornadoes.", "It was storm {s}'s {n} tornado, of {of}.",
         "Storm {s}'s {n} tornado of {of}.")
STORM_FIRST = ("It was the first tornado of storm {s}, which went on to produce {more} more.",
               "The first tornado of storm {s}; {more} more followed.",
               "It was storm {s}'s first tornado, the start of {of}.")
STORM_LAST = ("It was the last tornado of storm {s}, its {n}.", "The last of storm {s}'s {of} tornadoes.",
              "It was storm {s}'s final tornado, the last of {of}.")
STORM_ONLY = ("It was the only tornado of storm {s}.", "Storm {s} produced no other tornado.",
              "It was storm {s}'s only tornado.")
# scenes from a strong tornado's peak: one for (E)F3, two for (E)F4-5 (TOWNS where its path passed towns, OPEN
# where it passed none)
PEAK_SCENE = ("At its height it was visible from miles away, a dark column beneath the storm.",
              "Its roar would have been heard well before it arrived.",
              "Lightning flickered around it as it churned along.",
              "Subvortices could be seen spinning around its edge as it churned along.",
              "The rear-flank downdraft wrapped around it, carving a clear slot in the clouds behind it.",
              "Rain and hail curtains swept around it, at times hiding it from view.",
              "The storm's whole base seemed to rotate above it.")
PEAK_SCENE_OPEN = ("Lightning lit it up as it crossed the open country.",
                   "Out over open country it could be watched for miles.")
PEAK_SCENE_TOWNS = ("Power flashes would have marked its path as it crossed populated areas.",
                    "Through the towns along its path it would have left a swath of debris.")
RARE = ("A tornado like this would rank among the most significant of any outbreak.",
        "Violent tornadoes like this are rare: only about 2 % of tornadoes reach (E)F4 or (E)F5.",
        "In real life a tornado of this strength would be remembered for decades.")

# What winds of each (E)F rating do (the EF scale's damage indicators), for the strong tornadoes' accounts
DAMAGE = {
    "(E)F2": ("Winds of that strength tear the roofs off well-built houses, destroy mobile homes and snap or uproot "
              "large trees.",
              "At (E)F2, roofs come off frame houses, mobile homes are destroyed and large trees are snapped."),
    "(E)F3": ("Winds of that strength destroy entire stories of well-built houses, overturn trains and lift heavy cars "
              "off the ground.",
              "At (E)F3, whole stories of well-built houses are destroyed and most trees in a forest are uprooted."),
    "(E)F4": ("Winds of that strength level well-built houses and throw cars and large objects some distance.",
              "At (E)F4, well-constructed houses are levelled and cars are thrown."),
    "(E)F5": ("Winds of that strength sweep strong frame houses off their foundations, badly damage steel-reinforced "
              "concrete buildings and carry cars more than 100 m through the air.",
              "At (E)F5, well-built houses are swept away entirely, leaving bare foundations, and asphalt can be "
              "scoured from roads."),
}

# What a tornado looked like: a type that fits its rating, then one of that type's descriptions (illustrative: the
# model has no cloud to see).  Each description reads after "as", "into" or "became".
TYPES = {
    "rope": ("a thin rope funnel", "a narrow, snaking rope", "a pencil-thin rope reaching down from the cloud base",
             "a long, sinuous rope that kinked and twisted as it moved", "a delicate white rope"),
    "needle": ("a slender, needle-like funnel", "a drillbit-shaped funnel", "a sharp, tapering needle of cloud",
               "a narrow spike of a funnel", "a thin, pointed funnel boring down toward the ground"),
    "small cone": ("a small cone", "a short, stubby funnel", "a neat little cone under the wall cloud",
                   "a compact, bell-shaped funnel", "a small cone with a skirt of dust at its tip"),
    "dust whirl": ("a dusty whirl beneath a half-formed funnel", "a ragged, translucent funnel",
                   "a swirl of dust with only a partial funnel above it", "a spinning debris whirl under a "
                   "lowered cloud base", "a faint funnel half-hidden by blowing dust"),
    "elephant trunk": ("an elephant-trunk funnel, bending gracefully to the ground", "a long, curving trunk of a "
                       "funnel", "a funnel that drooped and swung like an elephant's trunk",
                       "a sagging, trunk-like funnel", "a bent, hose-like funnel trailing behind the storm"),
    "cone": ("a well-defined cone", "a dark, smooth-sided cone", "a broad cone narrowing to the ground",
             "a large cone with a churning debris cloud at its base", "a textbook cone, sharp-edged and dark"),
    "stovepipe": ("a stovepipe", "a cylindrical stovepipe reaching cleanly to the ground",
                  "a column of a tornado as wide at the ground as at the cloud", "a thick, straight-sided stovepipe",
                  "a dark stovepipe that barely changed width from top to bottom"),
    "tapered": ("a thick, tapering funnel", "a broad, tilted funnel", "a funnel that leaned forward into its path",
                "a heavy, tapered funnel", "a wide-topped funnel that narrowed sharply near the ground"),
    "multiple-vortex": ("a multiple-vortex tornado, with suction vortices whirling around its centre",
                        "a wide, churning tornado with several vortices inside it",
                        "a cluster of whirling vortices dancing around one another",
                        "a broad circulation with sub-vortices flashing in and out of view",
                        "a multiple-vortex tornado whose smaller funnels wrapped around each other"),
    "rain-wrapped": ("a rain-wrapped tornado, hard to see through the curtains of rain",
                     "a dark shape half-hidden by rain and hail", "a tornado so wrapped in rain it was nearly invisible",
                     "a murky, rain-shrouded funnel", "a tornado glimpsed only in flashes of lightning through the rain"),
    "wedge": ("a wide wedge", "a massive wedge, at times wider than it was tall", "a broad, boiling wedge",
              "a huge, low-hanging wedge", "a dark wall of a wedge, filling the horizon"),
    "rain-wrapped wedge": ("a dark, rain-wrapped wedge", "a huge wedge buried in rain and hail",
                           "a wedge so wrapped in rain that it looked like a dark wall",
                           "a massive, rain-shrouded wedge", "a wide wedge, its edges lost in the rain"),
    "massive stovepipe": ("a massive stovepipe, nearly as wide as it was tall", "an enormous, straight-sided column",
                          "a giant stovepipe grinding along the ground", "a huge, dark cylinder of a tornado",
                          "a towering stovepipe with a skirt of debris at its base"),
    "satellite": ("a large tornado with a smaller satellite tornado orbiting it",
                  "a wide funnel with a second, thinner tornado circling it",
                  "a violent main funnel trailed by a separate satellite tornado",
                  "a big tornado accompanied for a while by a smaller one spinning around it",
                  "a wedge with a rope-like satellite tornado dancing at its side"),
}
WEAK_TYPES = ("rope", "needle", "small cone", "dust whirl", "elephant trunk")
STRONG_TYPES = ("cone", "stovepipe", "tapered", "elephant trunk", "multiple-vortex", "rain-wrapped")
VIOLENT_TYPES = ("wedge", "multiple-vortex", "rain-wrapped wedge", "massive stovepipe", "satellite")
TYPE_WEIGHT = {"wedge": 2.0, "rope": 1.5, "cone": 1.5, "satellite": 0.4, "elephant trunk": 0.6}   # (others 1)
SHAPE_WEAK = tuple(d for k in WEAK_TYPES for d in TYPES[k])
SHAPE_STRONG = tuple(d for k in STRONG_TYPES for d in TYPES[k])
SHAPE_VIOLENT = tuple(d for k in VIOLENT_TYPES for d in TYPES[k])
SHAPE_BIRTH = ("a thin rope", "a narrow funnel", "a dusty swirl under the wall cloud", "a small, ragged funnel",
               "a lowering, rotating cloud base", "a short funnel dipping from the wall cloud",
               "a whirl of dust with a funnel slowly lowering above it", "a thin, wavering funnel",
               "a rotating curtain of cloud and dust", "a small cone")
# where the radar saw a debris signature (CC below 0.5): a clause on the shape
DEBRIS = (", with a large debris cloud swirling around its base", ", lofting debris high into the air",
          ", its base hidden in a dark debris cloud", ", with debris orbiting the funnel")

# A brief tornado shortly before its storm's strong one: one of these (no two alike on a map unless there are more
# precursors than wordings).  {r}: the strong tornado's rating, {later}: "12 min later" / "moments later".
PRECURSOR_MINUTES = 5.0        # a precursor lasts this long at most ...
PRECURSOR_WINDOW = 1800.0      # ... and lifts at most this long (s) before the strong ((E)F2+) one touches down
PRECURSOR = (
    "The storm briefly produced this tornado; its {r} tornado touched down {later}.",
    "It was a brief precursor to the storm's {r} tornado, which formed {later}.",
    "This short-lived tornado came ahead of the storm's main event: an {r} tornado followed {later}.",
    "The storm spun up this brief tornado while it was still organizing; the {r} tornado came {later}.",
    "It was a fleeting touchdown from a storm that produced an {r} tornado {later}.",
    "It was a warning shot from the storm: its {r} tornado touched down {later}.",
    "This quick spin-up was a sign of things to come; the same storm's {r} tornado formed {later}.",
    "The storm briefly produced a tornado here before its low-level rotation tightened into the {r} tornado {later}.",
    "It was short-lived, but the same storm went on to produce an {r} tornado {later}.",
    "It was one of the storm's brief early tornadoes; its {r} tornado followed {later}.",
    "The storm touched down briefly here, then regrouped and produced an {r} tornado {later}.",
    "This brief tornado hinted at what the storm could do: an {r} tornado touched down {later}.",
)


def _kind(r: int, minutes: float, rng) -> str:
    """The adjectives that open an account ('violent, long-track', 'brief', ...)."""
    if r >= RATINGS.index("(E)F4"):
        return rng.choice(("violent, long-track", "long-lived, violent")) if minutes >= 45 else "violent"
    if r >= RATINGS.index("(E)F2"):
        return rng.choice(("strong, long-lived", "long-tracked, strong")) if minutes >= 25 else "strong"
    return rng.choice(("brief", "short-lived")) if minutes <= 3 else rng.choice(("weak", "modest"))


def _list(names) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _survey_line(tor: Tornado, s: dict) -> str:
    """One sentence: the survey's rating against the model's true strength, and where its strongest damage was."""
    import random
    rng = random.Random(f"survey:{tor.pts[0][0]:.0f}:{tor.pts[0][1]:.0f}")
    true = tor.true_rating or tor.rating
    uh = tor.model is None
    if tor.rating == "(E)FU":
        return rng.choice(SURVEY_NONE_UH if uh else SURVEY_NONE).format(true=true)
    top = next((d for d in s.get("dis", ()) if d.get("rating_point")), None)
    at = ""
    if top is not None:
        art = "an" if top["name"][0] in "aeiou" and not top["name"].startswith("one") else "a"
        at = f", the strongest at {art} {top['name']}" + (f" {top['place']}" if top.get("place") else "")
    lines = SURVEYED if tor.rating == true else SURVEY_LOWER_UH if uh else SURVEY_LOWER
    return rng.choice(lines).format(r=tor.rating, true=true, at=at)


def describe(tor: Tornado, s: dict, path_m, clock, towns) -> str:
    """An archive-style account that follows one tornado through its life: where and when it touched down and
    what it looked like, how it moved, grew and peaked (the model's EF along its path, the towns it passed), how it
    weakened and lifted; then what winds of its rating do and what the rating rests on.  Longer for stronger and
    longer-lived tornadoes, worded a little differently for each."""
    import random
    a = np.asarray(tor.pts, dtype=float)
    rng = random.Random(f"{a[0, 0]:.0f}:{a[0, 1]:.0f}:{a[0, 2]:.0f}:{tor.rating}")
    t0, t1 = clock(a[0, 0]), clock(a[-1, 0])
    r, minutes, miles = RATINGS.index(tor.rating), s["minutes"], s["miles"]
    true_r = RATINGS.index(tor.true_rating or tor.rating)       # what it looked like follows its true strength
    secs = max(a[-1, 0] - a[0, 0], 60.0)
    dxy = path_m[-1] - path_m[0]
    head = COMPASS[int((math.degrees(math.atan2(dxy[0], dxy[1])) % 360.0) / 22.5 + 0.5) % 16]
    mph = math.hypot(*dxy) / secs * 2.23694
    place = lambda w: f" {w}" if w else ""
    when0, when1 = (f" at {t0}" if t0 else ""), (f" at {t1}" if t1 else "")
    kinds = (VIOLENT_TYPES if true_r >= RATINGS.index("(E)F4") else
             STRONG_TYPES if true_r >= RATINGS.index("(E)F2") else WEAK_TYPES)
    look = rng.choices(kinds, weights=[TYPE_WEIGHT.get(k, 1.0) for k in kinds])[0]
    shape = rng.choice(TYPES[look])
    s["look"] = look
    cc = (tor.model or {}).get("cc")
    debris = rng.choice(DEBRIS) if cc is not None and cc < 0.5 else ""
    move = rng.choice(FAST if mph >= 50 else MOVED).format(head=head, mph=f"{mph:.0f}")
    passed = []
    for p in path_m[:: max(1, len(path_m) // 60)]:
        for tx, ty, nm, st, kind, *_ in towns:
            if kind != "hamlet" and math.hypot(p[0] - tx, p[1] - ty) <= 3200.0 and f"{nm}, {st}" not in passed:
                passed.append(f"{nm}, {st}")
    towns_txt = rng.choice(TOWNS).format(t=_list(passed[:5]), s="s" if len(passed) > 1 else "") if passed else ""

    # touchdown
    opening = rng.choice(OPEN).format(kind=_kind(r, minutes, rng), where=place(s["from"]), when=when0)
    if tor.after is not None and tor.after <= 1200 and rng.random() < 0.6:
        opening = rng.choice(CYCLED) + opening[0].lower() + opening[1:]
    out = []
    if minutes <= 1 or miles < 0.3:
        out.append(f"{opening} as {shape} {rng.choice(BRIEF)}")
    elif minutes < 12 or r < RATINGS.index("(E)F1"):
        lift = f"{place(s['to'])}{when1}"
        out.append(f"{opening} as {shape} and {move} for {minutes} min and {miles} mi{debris}"
                   + (f", lifting{lift}." if lift else "."))
    else:
        # growth and peak (the model's EF along the path), then decay and lift-off
        out.append(f"{opening} as {rng.choice(SHAPE_BIRTH)} and {move}.")
        name = lambda e: RATINGS[1 + int(e)]
        e1, weaker = 0, False
        if tor.model is not None:
            q = tor.model["pts"]
            ef = np.asarray([max(0, int(p[3])) for p in q])
            tq = np.asarray([float(p[0]) for p in q])
            k, peak = int(np.argmax(ef)), int(ef.max())
            where, when = _place(float(q[k][1]), float(q[k][2]), towns), clock(tq[k])
            grow = (tq[k] - tq[0]) / 60.0
            fill = dict(e0=name(ef[0]), peak=name(peak), shape=shape, debris=debris, grow=f"{grow:.0f}",
                        where=where or "along its path", when=f" around {when}" if when else "")
            out.append(rng.choice(GROW if ef[0] < peak and grow >= 2 else QUICK).format(**fill))
            step = float(np.median(np.diff(tq))) if len(tq) > 1 else 30.0
            held = float((ef >= peak - 1).sum()) * step / 60.0
            if peak >= 2 and held >= 3:
                out.append(rng.choice(HELD).format(strong=name(peak - 1), held=f"{held:.0f}", towns=towns_txt))
            elif towns_txt:
                out.append(f"It kept going{towns_txt}.")
            e1 = int(ef[-1])
            weaker = e1 < peak
        else:
            out.append(rng.choice(GREW).format(shape=shape, debris=debris, towns=towns_txt))
        fill = dict(e1=name(e1), death=rng.choice(SHAPE_DEATH), where=place(s["to"]), when=when1,
                    minutes=minutes, miles=miles)
        out.append(rng.choice(END if weaker else FADE).format(**fill))

    # the scene at its peak (strong ones), what its winds do, the precursor note, the evidence
    if true_r >= RATINGS.index("(E)F3") and len(out) > 1:
        scenes = list(PEAK_SCENE) + list(PEAK_SCENE_TOWNS if passed else PEAK_SCENE_OPEN)
        n = 2 if true_r >= RATINGS.index("(E)F4") else 1
        out[2:2] = rng.sample(scenes, n)               # after the growth to its peak, before it weakens
    if tor.model is not None and r >= RATINGS.index("(E)F2"):
        out.append(rng.choice(DAMAGE[tor.rating]))
        if r >= RATINGS.index("(E)F4"):
            out.append(rng.choice(RARE))
    if tor.before is not None:
        k, strong = tor.before
        wait = (strong.pts[0][0] - tor.pts[-1][0]) / 60.0
        later = "moments later" if wait < 1.5 else f"{wait:.0f} min later"
        out.append(PRECURSOR[k % len(PRECURSOR)].format(r=strong.rating, later=later))
    if tor.model is not None:
        m = tor.model
        bits = [f"rotation (Vrot) {m['vrot'] * 2.23694:.0f} mph" if m.get("vrot") else "",
                f"a debris signature (CC {m['cc']:.2f})" if m.get("cc") is not None and m["cc"] < 0.8 else "",
                f"peak model wind {s['wind_mph']} mph" if s["wind_mph"] else ""]
        out.append(rng.choice(RADAR).format(bits=", ".join(b for b in bits if b)))
        out.append(rng.choice(RATED).format(r=tor.true_rating or s["rating"]))
    else:
        out.append(rng.choice(UH_ONLY).format(uh=f"{s['uh03']:,}", cap=UH_ONLY_MAX_RATING))
    out.append(_survey_line(tor, s))
    if tor.storm:
        lines = (STORM_ONLY if tor.of == 1 else STORM_FIRST if tor.nth == 1 else
                 STORM_LAST if tor.nth == tor.of else STORM)
        out.append(rng.choice(lines).format(n=_ordinal(tor.nth), s=tor.storm, of=tor.of, more=tor.of - 1))
    return " ".join(out)


def grid_scale(dx: float) -> float:
    return (1000.0 / max(float(dx), 250.0)) ** GRID_EXP


def link(points, every: float = 60.0) -> list[Track]:
    """Join the UH points into storm tracks: each sample's points to the live tracks whose last point is
    nearest (within LINK_SPEED x the time since it, plus LINK_SLACK), strongest point first; the rest start
    tracks.  Then a track that drops out for up to STITCH_GAP and comes back where its motion took it (stitch)
    goes on as the same storm."""
    pts = sorted((tuple(map(float, p)) for p in points), key=lambda p: (p[0], -p[3]))
    tracks: list[Track] = []
    live: list[Track] = []
    i = 0
    while i < len(pts):
        t = pts[i][0]
        now = []
        while i < len(pts) and pts[i][0] == t:
            now.append(pts[i])
            i += 1
        live = [tr for tr in live if t - tr.last[0] <= LINK_GAP]
        pairs = []
        for k, p in enumerate(now):
            for tr in live:
                d = math.hypot(p[1] - tr.last[1], p[2] - tr.last[2])
                if d <= LINK_SLACK + LINK_SPEED * (t - tr.last[0]):
                    pairs.append((d, k, id(tr), tr))
        used_p, used_t = set(), set()
        for d, k, key, tr in sorted(pairs, key=lambda q: q[0]):
            if k in used_p or key in used_t:
                continue
            tr.pts.append(now[k])
            used_p.add(k)
            used_t.add(key)
        for k, p in enumerate(now):
            if k not in used_p:
                tr = Track([p])
                tracks.append(tr)
                live.append(tr)
    return stitch(tracks)


def stitch(tracks: list[Track]) -> list[Track]:
    """Each track joined to the one that ended up to STITCH_GAP before it, if it starts within STITCH_DIST
    (+ a quarter of LINK_SPEED x the gap) of where that one's last few minutes of motion would have taken it."""
    out: list[Track] = []
    for tr in sorted(tracks, key=lambda t: t.pts[0][0]):
        best = None
        for old in out:
            gap = tr.pts[0][0] - old.last[0]
            if not 0 < gap <= STITCH_GAP:
                continue
            a = np.asarray(old.pts[-6:], dtype=float)
            v = (a[-1, 1:3] - a[0, 1:3]) / max(a[-1, 0] - a[0, 0], 60.0) if len(a) > 1 else np.zeros(2)
            gx, gy = a[-1, 1:3] + v * gap
            d = math.hypot(tr.pts[0][1] - gx, tr.pts[0][2] - gy)
            if d <= STITCH_DIST + 0.25 * LINK_SPEED * gap and (best is None or d < best[0]):
                best = (d, old)
        if best is not None:
            best[1].pts.extend(tr.pts)
        else:
            out.append(Track(list(tr.pts)))
    return out


def rate(pts, dx: float) -> str:
    """The (E)F rating of a UH-only tornado's points: the higher of its 0-3 km UH's (grid-scaled) and its
    wind's, at most UH_ONLY_MAX_RATING."""
    a = np.asarray(pts, dtype=float)
    s = grid_scale(dx)
    by_uh = int(np.searchsorted(np.asarray(EF_UH03) * s, a[:, 4].max(), side="right")) - 1
    by_wind = int(np.searchsorted(EF_WIND, a[:, 5].max(), side="right")) - 1
    return RATINGS[1 + min(max(by_uh, by_wind, 0), RATINGS.index(UH_ONLY_MAX_RATING) - 1)]


def _near(p, q) -> bool:
    return abs(p[0] - q[0]) <= MATCH_SLACK and math.hypot(p[1] - q[1], p[2] - q[2]) <= MATCH_DIST


def tornadoes(tracks: list[Track], dx: float, every: float = 60.0, model=()) -> list[Tornado]:
    """The model's own tornadoes (``model``: state.json "tornado_tracks"), each as it is, then the UH-only ones:
    on each storm track, minutes the model saw no tornado at, starting once the storm is MIN_AGE old with 0-3 km
    UH at least the run's level (UH_ONLY_LEVEL x the UH at the model's tornadoes, TOR_UH03 at least) and SURGE x
    its BASE_SPAN median, under 2-5 km UH of TOR_UH25, lasting while it stays above UH_ONLY_KEEP x that level
    (GAP missed samples allowed), joined across MERGE, UH_ONLY_MIN_MINUTES long at least."""
    s = grid_scale(dx)
    model = [m for m in (model or ()) if len(m.get("pts") or ()) >= 2
             and (m["pts"][-1][0] - m["pts"][0][0]) / 60.0 >= MODEL_MIN_MINUTES]
    mpts = [q for m in model for q in m["pts"]]
    out: list[Tornado] = []

    def storm_of(pts):
        """The storm track with most points near ``pts`` (0: none)."""
        best, n_best = 0, 0
        for n, tr in enumerate(tracks, 1):
            k = sum(1 for p in tr.pts for q in pts[::2] if _near(p, q))
            if k > n_best:
                best, n_best = n, k
        return best

    for m in model:
        q = m["pts"]
        near_uh = [[p for tr in tracks for p in tr.pts if _near(p, a)] for a in q]
        pts = [[float(a[0]), float(a[1]), float(a[2]), max((p[3] for p in u), default=0.0),
                max((p[4] for p in u), default=0.0), float(m.get("wind") or 0.0)] for a, u in zip(q, near_uh)]
        out.append(Tornado(pts, RATINGS[1 + max(0, min(5, int(m.get("ef", 0))))], storm_of(q), model=m))

    at_model = [p[4] for tr in tracks for p in tr.pts if any(_near(p, q) and abs(p[0] - q[0]) <= 30.0 for q in mpts)]
    on = max(TOR_UH03 * s, UH_ONLY_LEVEL * float(np.median(at_model))) if at_model else TOR_UH03 * s
    for n, tr in enumerate(tracks, 1):
        a = np.asarray(tr.pts, dtype=float)
        segs, seg, miss, base = [], [], 0, 0.0
        for p in tr.pts:
            if any(_near(p, q) for q in mpts):           # the model's own tornado, drawn already
                if seg:
                    segs.append(seg)
                seg, miss = [], 0
                continue
            if not seg:
                past = a[(a[:, 0] >= p[0] - BASE_SPAN) & (a[:, 0] < p[0]), 4]
                base = float(np.median(past)) if len(past) else 0.0
                if p[0] - a[0, 0] >= MIN_AGE and p[3] >= TOR_UH25 * s and p[4] >= on and p[4] >= SURGE * base:
                    seg, miss = [p], 0
                continue
            if p[4] >= UH_ONLY_KEEP * on and p[4] > base:      # ends as the rotation falls back to before it
                seg.append(p)
                miss = 0
            else:
                miss += 1
                if miss > GAP:
                    segs.append(seg)
                    seg = []
        if seg:
            segs.append(seg)
        joined: list = []
        for g in segs:
            if joined and g[0][0] - joined[-1][-1][0] <= MERGE:
                joined[-1] = joined[-1] + g
            else:
                joined.append(g)
        for g in joined:
            if (g[-1][0] - g[0][0]) / 60.0 + 1.0 >= UH_ONLY_MIN_MINUTES:
                out.append(Tornado(g, rate(g, dx), n))
    out.sort(key=lambda t: t.pts[0][0])
    number: dict = {}                    # storms numbered 1, 2, ... in the order of their first tornado
    count: dict = {}
    lifted: dict = {}
    for t in out:
        if t.storm:
            t.storm = number.setdefault(t.storm, len(number) + 1)
            count[t.storm] = t.nth = count.get(t.storm, 0) + 1
            t.after = t.pts[0][0] - lifted[t.storm] if t.storm in lifted else None
            lifted[t.storm] = max(lifted.get(t.storm, -math.inf), t.pts[-1][0])
    for t in out:
        if t.storm:
            t.of = count[t.storm]
    return out


def _precursors(out: list[Tornado]) -> None:
    """Brief (E)F0-1 tornadoes shortly before their storm's (E)F2+ (by their ratings as they now stand) get the
    precursor note, its wordings dealt out so none repeats until all are used."""
    for t in out:
        t.before = None
    strong = [t for t in out if t.storm and RATINGS.index(t.rating) >= RATINGS.index("(E)F2")]
    brief = [t for t in out if t.storm and (t.pts[-1][0] - t.pts[0][0]) / 60.0 + 1.0 <= PRECURSOR_MINUTES
             and RATINGS.index(t.rating) < RATINGS.index("(E)F2")]
    if brief:
        import random
        order = list(range(len(PRECURSOR)))
        random.Random(f"{brief[0].pts[0][0]:.0f}:{len(out)}").shuffle(order)     # dealt out, no repeats
        k = 0
        for t in brief:
            nxt = [b for b in strong if b.storm == t.storm and 0 <= b.pts[0][0] - t.pts[-1][0] <= PRECURSOR_WINDOW]
            if nxt:
                t.before = (order[k % len(order)], min(nxt, key=lambda b: b.pts[0][0]))
                k += 1


def smooth_path(pts, step: float = 15.0) -> list:
    """A UH-only tornado's path (km) as a smooth curve through its UH positions instead of their cell-to-cell
    zig-zag: x(t) and y(t) fitted by least squares -- a line for up to 4 points, a parabola for more, a cubic
    from 12 -- sampled every ``step`` s."""
    a = np.asarray(pts, dtype=float)
    if len(a) < 2:
        return [[round(a[0, 1] / 1000.0, 2), round(a[0, 2] / 1000.0, 2)]]
    t = a[:, 0] - a[0, 0]
    deg = 1 if len(a) <= 4 else 2 if len(a) < 12 else 3
    span = max(t[-1], 1.0)
    u = t / span                                    # (well conditioned)
    cx, cy = np.polyfit(u, a[:, 1], deg), np.polyfit(u, a[:, 2], deg)
    tt = np.linspace(0.0, 1.0, max(2, int(span / step) + 1))
    return [[round(float(x) / 1000.0, 2), round(float(y) / 1000.0, 2)]
            for x, y in zip(np.polyval(cx, tt), np.polyval(cy, tt))]


# ------------------------------------------------------------------------------------------------ the map
# the map zooms out as far as the whole contiguous US and the seas around it (lat, lon box; more if the tracks are
# outside); its land and lines reach over the much larger LAND_BOX, so their cut edges are never in view
US_BOX = (20.0, -128.0, 52.0, -62.0)
LAND_BOX = (5.0, -170.0, 75.0, -40.0)
LAND, WATER = (128, 133, 133), (77, 96, 101)     # the archive's land and water


def _us_box(proj, box=US_BOX) -> tuple:
    """A (lat0, lon0, lat1, lon1) box's outline in proj km: (x0, y0, x1, y1)."""
    la0, lo0, la1, lo1 = box
    t = np.linspace(0.0, 1.0, 60)
    lat = np.concatenate([la0 + 0 * t, la1 + 0 * t, la0 + (la1 - la0) * t, la0 + (la1 - la0) * t])
    lon = np.concatenate([lo0 + (lo1 - lo0) * t, lo0 + (lo1 - lo0) * t, lo0 + 0 * t, lo1 + 0 * t])
    x, y = proj.fwd(lat, lon)
    return float(x.min()) / 1e3, float(y.min()) / 1e3, float(x.max()) / 1e3, float(y.max()) / 1e3


def _clip(lines, box) -> list:
    """Map lines ([x0, y0, x1, y1, ...] km) cut to box (x0, y0, x1, y1): the runs of points inside it."""
    bx0, by0, bx1, by1 = box
    out = []
    for flat in lines:
        a = np.asarray(flat, dtype=float).reshape(-1, 2)
        inside = (a[:, 0] >= bx0) & (a[:, 0] <= bx1) & (a[:, 1] >= by0) & (a[:, 1] <= by1)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(np.int8), [0]])))
        for i, j in zip(edges[0::2], edges[1::2]):
            if j - i >= 2:
                out.append(np.round(a[i:j].ravel(), 2).tolist())
    return out


def _land_png(proj, x0, y0, x1, y1, most: int = 4000) -> tuple[str, list]:
    """The land (Natural Earth land mask) over the map box as a PNG data URI (land opaque, water clear: the
    page's background is the water, so the sea goes on past the picture), and its box in km."""
    from PIL import Image
    from arhtmodelviewer.hurricane import land_mask
    is_land = land_mask()
    px = max(x1 - x0, y1 - y0) / most
    nx = max(2, int((x1 - x0) / px))
    ny = max(2, int((y1 - y0) / px))
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y1, y0, ny))
    lat, lon = proj.inv(X * 1000.0, Y * 1000.0)
    land = is_land(lat, lon) if is_land is not None else np.ones_like(X, dtype=bool)
    img = np.zeros((ny, nx, 4), np.uint8)
    img[land] = LAND + (255,)
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), [x0, y0, x1, y1]


def outbreak(summaries: list) -> dict:
    """The whole outbreak at a glance (the map's summary panel): counts by rating, when it began and ended, how
    many storms made tornadoes, the combined path, the strongest and the longest, and a short account."""
    by = {r: sum(s["rating"] == r for s in summaries) for r in RATINGS[::-1] if any(s["rating"] == r for s in summaries)}
    if not summaries:
        return {"count": 0, "by_rating": {}, "text": "No tornadoes in this run."}
    first = min(summaries, key=lambda s: s["t0"])
    last = max(summaries, key=lambda s: s["t0"] + 60.0 * s["minutes"])
    rank = lambda s: (RATINGS.index(s["rating"]), s["miles"])
    top, longest = max(summaries, key=rank), max(summaries, key=lambda s: s["miles"])
    storms = len({s["storm"] for s in summaries if s["storm"]})
    miles = sum(s["miles"] for s in summaries)
    sig = sum(RATINGS.index(s["rating"]) >= RATINGS.index("(E)F2") for s in summaries)
    seen = sum(s["source"] == "model" for s in summaries)
    n = len(summaries)
    span = (f" between {first['start'][-6:]} and {last['end']}" if first.get("start") and last.get("end") else "")
    bare = lambda w: w[3:] if w.startswith("in ") else w                # "from in X" -> "from X"
    route = lambda s: (f" from {bare(s['from'])} to {bare(s['to'])}" if s.get("from") and s.get("to") else "")
    text = [f"{n} tornado{'es' if n != 1 else ''} touched down{span} from {storms} storm{'s' if storms != 1 else ''}, "
            f"over {miles:.0f} mi of combined path."]
    text.append(f"The strongest was an {top['rating']} that lasted "
                f"{top['minutes']} min and tracked {top['miles']} mi{route(top)}.")
    if longest is not top:
        text.append(f"The longest track was {longest['miles']} mi ({longest['rating']}, {longest['minutes']} min).")
    text.append(f"{sig} of them {'was' if sig == 1 else 'were'} significant ((E)F2 or stronger)." if sig else
                "All were weak ((E)F0-(E)F1).")
    text.append(f"{seen} {'was' if seen == 1 else 'were'} followed on the model's radar; "
                f"{n - seen} {'is' if n - seen == 1 else 'are'} estimated from the storms' rotation alone.")
    return {"count": n, "by_rating": by, "storms": storms, "miles": round(miles, 1),
            "first": first.get("start"), "last": last.get("end"), "significant": sig, "text": " ".join(text)}


HAMLET_LABEL_KM = 40.0     # hamlets are labelled this near a track (km; on a grid of this size)
_warned_land = False


def _projected_places(proj):
    """Every place (places.load()) and its projected position (km), as arrays: (rows, x, y)."""
    rows = places.load()
    x, y = proj.fwd(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
    return rows, np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def _cat_at(proj):
    """The MODIS land-use category at projected points (m), or None (warned once) without the land cover."""
    global _warned_land
    from arhtmodelviewer import landcover
    lc = landcover.load()
    if lc is None:
        if not _warned_land:
            print("land cover not found (OARHT data/landcover): the survey treats all open land as cropland")
            _warned_land = True
        return None
    return lambda x, y: lc.category(*proj.inv(x, y))


def analyse(state: dict):
    """The run's tornadoes, surveyed: (tornadoes weakest first, projection, dx).  Each is found (tornadoes()),
    given its true strength along its path and widths, and surveyed (survey.py); its rating becomes the
    survey's, and the precursor notes follow the surveyed ratings."""
    import random
    from arhtmodelviewer import geo
    p = state["proj"]
    proj = geo.Lambert(p["lat0"], p["lon0"], p.get("truelat1"), p.get("truelat2"))
    dx = float(state.get("dx") or state.get("grid", {}).get("dx") or 1000.0)
    tors = tornadoes(link(state.get("uh_points") or []), dx, model=state.get("tornado_tracks") or ())
    rows, px, py = _projected_places(proj)
    cat_at = _cat_at(proj)
    run_id = state.get("run_id", "")
    uh_ef = lambda q: RATINGS.index(rate(q, dx)) - 1
    for t in tors:
        prof = survey.profile(t.pts, t.model, t.path(), uh_ef)
        t.true_rating = RATINGS[survey.ef_of(float(prof[:, 3].max())) + 1]     # the peak of its smoothed strength
        rng = random.Random(f"{run_id}:{t.pts[0][0]:.0f}:{t.pts[0][1]:.0f}:{t.pts[0][2]:.0f}")
        widths = survey.widths_yd(prof, rng)
        reach = float(widths.max()) * 0.9144 / 2.0 / 1000.0 + 5.0            # km: towns that can reach the path
        x0, y0 = prof[:, 1].min() / 1000.0 - reach, prof[:, 2].min() / 1000.0 - reach
        x1, y1 = prof[:, 1].max() / 1000.0 + reach, prof[:, 2].max() / 1000.0 + reach
        k = np.nonzero((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1))[0]
        towns = [(px[i] * 1000.0, py[i] * 1000.0, rows[i]["pop"], rows[i]["kind"]) for i in k]
        t.dis, ef = survey.survey(prof, widths, rng, cat_at, towns, RATINGS.index(t.true_rating) - 1)
        t.widths = [float(w) for w in widths]
        t.rating = RATINGS[ef + 1]
    _precursors(tors)
    return sorted(tors, key=lambda t: RATINGS.index(t.rating)), proj, dx


def page_data(state: dict) -> dict:
    """Everything the page draws: map lines and land, labels, the surveyed tornadoes and the outbreak."""
    from arhtmodelviewer import geo
    tors, proj, dx = analyse(state)
    start_ms = state.get("start_ms")
    pts = [p[1:3] for p in state.get("uh_points") or []] + [q[1:3] for t in tors for q in t.pts]
    if pts:
        a = np.asarray(pts, dtype=float) / 1000.0
        cx, cy = (a.min(axis=0) + a.max(axis=0)) / 2.0
        half = max(float((a.max(axis=0) - a.min(axis=0)).max()) / 2.0 + 250.0, 350.0)
    else:
        cx = cy = 0.0
        half = 500.0
    ux0, uy0, ux1, uy1 = _us_box(proj)
    box = (min(ux0, cx - 2 * half), min(uy0, cy - 2 * half), max(ux1, cx + 2 * half), max(uy1, cy + 2 * half))
    lx0, ly0, lx1, ly1 = _us_box(proj, LAND_BOX)
    lbox = (min(lx0, box[0] - 1500), min(ly0, box[1] - 1500), max(lx1, box[2] + 1500), max(ly1, box[3] + 1500))
    reach = max(abs(v) for v in lbox) + 50.0
    lines = {k: _clip(v, lbox) for k, v in geo.map_lines(proj, half_width_km=min(reach, 9000.0)).items()}
    land, lbox = _land_png(proj, *lbox)
    rows, px, py = _projected_places(proj)
    near = (cx - half - 100.0, cy - half - 100.0, cx + half + 100.0, cy + half + 100.0)   # km about the tracks
    inside = lambda b: (px >= b[0]) & (px <= b[2]) & (py >= b[1]) & (py <= b[3])
    in_near, in_box = inside(near), inside(box)
    g = HAMLET_LABEL_KM                     # hamlets labelled only in grid cells at or next to a track's
    cells = {(int(math.floor(x / g)) + i, int(math.floor(y / g)) + j)
             for t in tors for x, y in t.path() for i in (-1, 0, 1) for j in (-1, 0, 1)}
    cities, towns = [], []
    for i in np.nonzero(in_near | in_box)[0]:
        r, x, y = rows[i], float(px[i]), float(py[i])
        hamlet = r["kind"] == "hamlet"
        if in_near[i]:
            towns.append((x * 1000.0, y * 1000.0, r["name"], r["state"], r["kind"], r["pop"]))  # accounts' places
        # labels: cities everywhere on the map; near the tracks every town and CDP, and hamlets close to a track
        if (r["pop"] >= 15000 and in_box[i]) or (in_near[i] and (
                not hamlet or (int(math.floor(x / g)), int(math.floor(y / g))) in cells)):
            cities.append([round(x, 2), round(y, 2), r["name"], int(r["pop"]), r["kind"]])
    summaries = [t.summary(start_ms, towns) for t in tors]
    return {
        "view": [cx, cy, half],
        "lines": {k: lines.get(k, []) for k in ("states", "borders", "coast", "lakes", "counties")},
        "land": land, "lbox": lbox, "box": box, "water_color": "#%02x%02x%02x" % WATER, "cities": cities,
        "colors": COLORS, "ratings": list(RATINGS[::-1]),
        "di_colors": {RATINGS[k + 1]: c for k, c in survey.DI_COLORS.items()},
        "tornadoes": [dict(sm, path=t.path()) for t, sm in zip(tors, summaries)],
        "outbreak": outbreak(summaries),
        "title": f"OARHT run {state.get('run_id', '')}",
    }


def _page(data: dict) -> str:
    return PAGE.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))


def build_map(state: dict) -> str:
    """The HTML page: the map alone."""
    return _page(page_data(state))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Tornado tracks</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#4d6065;font-family:"Segoe UI",Arial,sans-serif}
canvas{display:block;width:100%;height:100%;cursor:grab}
#legend{position:absolute;top:12px;right:12px;background:#fff;padding:4px 6px 6px;font:13px "Segoe UI",Arial;
  box-shadow:0 1px 4px #0006}
#legend div.k{color:#fff;text-align:center;padding:2px 10px;margin-top:2px;cursor:pointer;user-select:none}
#legend div.k.off{opacity:.25;text-decoration:line-through}
#legend .hint{font-size:11px;color:#555;margin-top:4px}
#filters{position:absolute;top:12px;left:12px;background:#fff;padding:5px 8px;font:13px "Segoe UI",Arial;
  box-shadow:0 1px 4px #0006}
#filters select{font:13px "Segoe UI",Arial;margin-left:4px}
#tip{position:absolute;display:none;background:#fff;color:#111;font:12px "Segoe UI",Arial;padding:6px 8px;
  box-shadow:0 1px 6px #0008;pointer-events:none;white-space:nowrap}
#sumbtn{position:absolute;left:12px;bottom:12px;padding:6px 12px;border:0;background:#fff;color:#111;
  font:13px "Segoe UI",Arial;box-shadow:0 1px 4px #0006;cursor:pointer}
#sumbtn:hover{background:#eef}
#info{position:absolute;display:none;left:12px;bottom:52px;width:340px;max-height:calc(100% - 80px);overflow:auto;background:#fff;color:#111;
  font:13px "Segoe UI",Arial;box-shadow:0 1px 6px #0008}
#info .h{color:#fff;padding:5px 8px;font-weight:600}
#info p{margin:8px;line-height:1.35}
#info table{margin:0 8px 8px;border-collapse:collapse;font-size:12px}
#info td{padding:1px 10px 1px 0}
</style></head><body>
<canvas id="map"></canvas><div id="legend">Rating:</div><div id="filters">Storm<select id="storm"></select></div><div id="tip"></div><div id="info"></div><button id="sumbtn">Show outbreak summary</button>
<script>
const D = /*DATA*/null;
const cv = document.getElementById('map'), g = cv.getContext('2d'), tip = document.getElementById('tip');
let [cx, cy, half] = D.view, scale = 1;              // km at the centre, km per CSS pixel
const land = new Image(); land.src = D.land; land.onload = draw;
// filters: click a rating in the legend to hide or show it; pick a storm to see only its tornadoes
const hidden = new Set();
let onlyStorm = 0;
const shown = t => !hidden.has(t.rating) && (!onlyStorm || t.storm === onlyStorm);
for (const r of D.ratings) {
  const k = document.createElement('div'); k.className = 'k'; k.textContent = r; k.style.background = D.colors[r];
  k.title = 'click to hide or show ' + r + ' tornadoes';
  k.onclick = () => { hidden.has(r) ? hidden.delete(r) : hidden.add(r); k.classList.toggle('off', hidden.has(r)); draw(); };
  document.getElementById('legend').appendChild(k);
}
document.getElementById('legend').insertAdjacentHTML('beforeend', '<div class="hint">click to filter</div>');
const stormSel = document.getElementById('storm');
{
  const by = {};
  for (const t of D.tornadoes) if (t.storm) (by[t.storm] = by[t.storm] || []).push(t);
  const top = ts => ts.reduce((a, b) => D.ratings.indexOf(b.rating) < D.ratings.indexOf(a.rating) ? b : a).rating;
  stormSel.add(new Option(`All storms (${D.tornadoes.length} tornadoes)`, 0));
  for (const n of Object.keys(by).map(Number).sort((a, b) => a - b))
    stormSel.add(new Option(`Storm ${n}: ${by[n].length} tornado${by[n].length === 1 ? '' : 'es'}, strongest ${top(by[n])}`, n));
  if (Object.keys(by).length === 0) document.getElementById('filters').style.display = 'none';
}
stormSel.onchange = () => {
  onlyStorm = Number(stormSel.value);
  const ts = D.tornadoes.filter(t => !onlyStorm || t.storm === onlyStorm);
  if (onlyStorm && ts.length) {                     // zoom to the storm's tracks
    const xs = ts.flatMap(t => t.path.map(p => p[0])), ys = ts.flatMap(t => t.path.map(p => p[1]));
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    cx = (x0 + x1) / 2; cy = (y0 + y1) / 2;
    scale = Math.min(Math.max(1.4 * Math.max((x1 - x0) / innerWidth, (y1 - y0) / innerHeight), 0.05), maxScale());
  }
  draw();
};
function fit() {
  cv.width = innerWidth * devicePixelRatio; cv.height = innerHeight * devicePixelRatio;
  if (!fit.done) { scale = 2 * half / Math.min(innerWidth, innerHeight); fit.done = true; }
  draw();
}
const sx = x => (innerWidth / 2 + (x - cx) / scale), sy = y => (innerHeight / 2 - (y - cy) / scale);
function poly(flat, close) {
  g.beginPath();
  for (let i = 0; i < flat.length; i += 2) {
    const X = sx(flat[i]), Y = sy(flat[i + 1]);
    i ? g.lineTo(X, Y) : g.moveTo(X, Y);
  }
  if (close) g.closePath();
}
const boxes = {};                                   // each line's bounding box (km), to skip the off-screen ones
function layer(name, color, width, dash) {
  const ls = D.lines[name] || [];
  if (!boxes[name]) boxes[name] = ls.map(l => {
    let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
    for (let i = 0; i < l.length; i += 2) { a = Math.min(a, l[i]); c = Math.max(c, l[i]); b = Math.min(b, l[i + 1]); d = Math.max(d, l[i + 1]); }
    return [a, b, c, d];
  });
  const vx0 = cx - innerWidth / 2 * scale, vx1 = cx + innerWidth / 2 * scale;
  const vy0 = cy - innerHeight / 2 * scale, vy1 = cy + innerHeight / 2 * scale;
  g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash || []);
  g.beginPath();
  ls.forEach((l, k) => {
    const [a, b, c, d] = boxes[name][k];
    if (c < vx0 || a > vx1 || d < vy0 || b > vy1) return;
    let px = sx(l[0]), py = sy(l[1]);
    g.moveTo(px, py);
    for (let i = 2; i < l.length; i += 2) {         // points within ~1 px of the last one drawn add nothing
      const X = sx(l[i]), Y = sy(l[i + 1]);
      if (i + 2 < l.length && Math.abs(X - px) + Math.abs(Y - py) < 1.2) continue;
      g.lineTo(X, Y); px = X; py = Y;
    }
  });
  g.stroke();
  g.setLineDash([]);
}
function trackWidth(t) { return 0.8 * Math.max(3, Math.min(10, 3 + D.ratings.length - 1 - D.ratings.indexOf(t.rating))) * Math.max(0.6, Math.min(1.6, 3 / scale)); }
function draw() {
  const r = devicePixelRatio;
  g.setTransform(r, 0, 0, r, 0, 0);
  g.fillStyle = D.water_color; g.fillRect(0, 0, innerWidth, innerHeight);
  const [x0, y0, x1, y1] = D.lbox;
  if (land.complete) { g.imageSmoothingEnabled = true; g.drawImage(land, sx(x0), sy(y1), (x1 - x0) / scale, (y1 - y0) / scale); }
  if (scale < 1.2) layer('counties', 'rgba(255,255,255,0.18)', 0.6);
  layer('lakes', 'rgba(255,255,255,0.35)', 0.8);
  layer('coast', 'rgba(255,255,255,0.35)', 0.8);
  layer('states', 'rgba(255,255,255,0.85)', 1.2, [4, 3]);
  layer('borders', '#ffffff', 2);
  // cities: more of them as you zoom in
  g.font = '15px "Segoe UI",Arial'; g.textAlign = 'center'; g.textBaseline = 'middle';
  const minPop = scale > 3 ? 250000 : scale > 1.5 ? 100000 : scale > 0.6 ? 40000 : scale > 0.3 ? 15000
    : scale > 0.15 ? 5000 : scale > 0.08 ? 1000 : scale > 0.04 ? 1 : 0;   // km per pixel: every town, then hamlets
  const placed = [];
  for (const [x, y, name, pop, kind] of D.cities.slice().sort((a, b) => b[3] - a[3])) {
    if (kind === 'hamlet' ? minPop > 0 : pop < minPop) continue;
    g.font = pop >= 15000 ? '15px "Segoe UI",Arial' : kind === 'hamlet' ? '11px "Segoe UI",Arial' : '12px "Segoe UI",Arial';
    const X = sx(x), Y = sy(y), w = g.measureText(name).width / 2 + 4;
    if (X < -50 || Y < -20 || X > innerWidth + 50 || Y > innerHeight + 20) continue;
    if (placed.some(([a, b, c]) => Math.abs(a - X) < w + c && Math.abs(b - Y) < 18)) continue;
    placed.push([X, Y, w]);
    g.lineWidth = 3; g.strokeStyle = 'rgba(60,70,72,0.9)'; g.strokeText(name, X, Y);
    g.fillStyle = kind === 'hamlet' ? '#c4cbcb' : '#e8ecec'; g.fillText(name, X, Y);
  }
  // tornadoes, weakest first so the violent ones sit on top
  g.lineCap = 'round'; g.lineJoin = 'round';
  for (const t of D.tornadoes) {
    if (!shown(t)) continue;
    const w = trackWidth(t), flat = t.path.flat();
    g.strokeStyle = D.colors[t.rating]; g.fillStyle = D.colors[t.rating]; g.lineWidth = w;
    if (t.path.length > 1) { poly(flat); g.stroke(); }
    else { g.beginPath(); g.arc(sx(flat[0]), sy(flat[1]), w * 0.8, 0, 7); g.fill(); }
    // the start: a white dot with the rating's ring
    g.beginPath(); g.arc(sx(flat[0]), sy(flat[1]), Math.max(1.5, w * 0.3), 0, 7);
    g.fillStyle = '#fff'; g.fill();
  }
}
// pan and zoom
let drag = null;
cv.onmousedown = e => { drag = [e.clientX, e.clientY, cx, cy]; cv.style.cursor = 'grabbing'; };
onmouseup = () => { drag = null; cv.style.cursor = 'grab'; };
onmousemove = e => {
  if (drag) { cx = drag[2] - (e.clientX - drag[0]) * scale; cy = drag[3] + (e.clientY - drag[1]) * scale; draw(); }
  hover(e);
};
// smooth zoom: the wheel sets a target, each frame goes a quarter of the way there about the point under the mouse
let target = null, anchor = null, frame = 0;
const maxScale = () => 1.15 * Math.max((D.box[2] - D.box[0]) / innerWidth, (D.box[3] - D.box[1]) / innerHeight);
cv.onwheel = e => {
  e.preventDefault();
  target = Math.min(Math.max((target || scale) * Math.exp(e.deltaY * 0.0015), 0.02), maxScale());
  anchor = [e.clientX, e.clientY, cx + (e.clientX - innerWidth / 2) * scale, cy - (e.clientY - innerHeight / 2) * scale];
  if (!frame) frame = requestAnimationFrame(zoomStep);
};
function zoomStep() {
  frame = 0;
  if (target === null) return;
  const done = Math.abs(Math.log(target / scale)) < 0.002;
  scale = done ? target : scale * Math.pow(target / scale, 0.25);
  const [mx, my, wx, wy] = anchor;
  cx = wx - (mx - innerWidth / 2) * scale; cy = wy + (my - innerHeight / 2) * scale;
  draw();
  if (done) target = null; else frame = requestAnimationFrame(zoomStep);
}
function pick(e) {                                  // the tornado track under the mouse (within 9 px), or null
  let best = null, bd = 9;
  for (const t of D.tornadoes) {
    if (!shown(t)) continue;
    const P = t.path.map(([x, y]) => [sx(x), sy(y)]);
    for (let i = 0; i < P.length; i++) {
      const [ax, ay] = P[i], [bx, by] = P[Math.min(i + 1, P.length - 1)];
      const vx = bx - ax, vy = by - ay, L = vx * vx + vy * vy;
      const u = L ? Math.max(0, Math.min(1, ((e.clientX - ax) * vx + (e.clientY - ay) * vy) / L)) : 0;
      const d = Math.hypot(e.clientX - ax - u * vx, e.clientY - ay - u * vy);
      if (d < bd) { bd = d; best = t; }
    }
  }
  return best;
}
function hover(e) {
  const best = drag ? null : pick(e);
  if (!best) { tip.style.display = 'none'; cv.style.cursor = drag ? 'grabbing' : 'grab'; return; }
  cv.style.cursor = 'pointer';
  tip.innerHTML = `<span style="color:${D.colors[best.rating]}">${best.rating}</span> tornado (estimated)<br>` +
    (best.start ? `${best.start}<br>` : '') +
    `${best.minutes} min, ${best.miles} mi · storm ${best.storm || '?'}<br>` +
    (best.source === 'model' ? 'seen on the model\'s radar' : 'from the storm\'s rotation (UH) only') +
    '<br><i>click for the full account</i>';
  tip.style.display = 'block'; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
}
// a click (not a drag) on a track opens its account; anywhere else closes it
let downAt = null;
cv.addEventListener('mousedown', e => { downAt = [e.clientX, e.clientY]; });
cv.addEventListener('mouseup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const t = pick(e), box = document.getElementById('info');
  if (!t) { box.style.display = 'none'; sumbtn.textContent = 'Show outbreak summary'; return; }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  box.innerHTML = `<div class="h" style="background:${D.colors[t.rating]}">${esc(t.rating)} tornado` +
    (t.start ? ` · ${esc(t.start)}` : '') + `</div><p>${esc(t.text)}</p>` +
    `<table><tr><td>Length</td><td>${t.miles} mi, ${t.minutes} min</td></tr>` +
    (t.look ? `<tr><td>Looked like</td><td>${esc(t.look)}</td></tr>` : '') +
    `<tr><td>Peak model wind</td><td>${t.wind_mph} mph</td></tr>` +
    `<tr><td>0-3 km UH</td><td>${t.uh03} m²/s²</td></tr><tr><td>2-5 km UH</td><td>${t.uh25} m²/s²</td></tr></table>`;
  box.dataset.what = 'tornado'; box.style.display = 'block'; sumbtn.textContent = 'Show outbreak summary';
});
// the outbreak summary, in the same panel as a tornado's account
const sumbtn = document.getElementById('sumbtn');
sumbtn.onclick = () => {
  const box = document.getElementById('info'), o = D.outbreak;
  if (box.style.display === 'block' && box.dataset.what === 'outbreak') {
    box.style.display = 'none'; sumbtn.textContent = 'Show outbreak summary'; return;
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const rows = Object.entries(o.by_rating).map(([r, k]) =>
    `<tr><td><span style="background:${D.colors[r]};color:#fff;padding:0 6px">${esc(r)}</span></td><td>${k}</td></tr>`).join('');
  box.innerHTML = `<div class="h" style="background:#333">Outbreak summary · ${o.count} tornado${o.count === 1 ? '' : 'es'}</div>` +
    `<p>${esc(o.text)}</p><table>${rows}` +
    (o.count ? `<tr><td>Combined path</td><td>${o.miles} mi</td></tr><tr><td>Tornadic storms</td><td>${o.storms}</td></tr>` : '') +
    `</table>`;
  box.dataset.what = 'outbreak'; box.style.display = 'block'; sumbtn.textContent = 'Hide outbreak summary';
};
onresize = fit; fit();
</script></body></html>
"""


def newest_run() -> Path | None:
    runs = OARHT / "output" / "runs"
    for d in sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True) if runs.is_dir() else []:
        f = d / "state.json"
        if f.is_file():
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("uh_points"):
                    return f
            except (OSError, ValueError):
                continue
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", help="run folder or its state.json (default: the newest with UH points)")
    ap.add_argument("--out", help="the HTML file to write (default: output/<run id>.html here)")
    ap.add_argument("--no-open", action="store_true", help="do not open it in the browser")
    a = ap.parse_args(argv)
    src = Path(a.run) if a.run else newest_run()
    if src is None:
        print("No OARHT run with UH points found in", OARHT / "output" / "runs")
        return 1
    if src.is_dir():
        src = src / "state.json"
    state = json.loads(src.read_text(encoding="utf-8"))
    if not state.get("uh_points"):
        print(f"{src} has no UH points: the run was made before OARHT recorded them")
        return 1
    out = Path(a.out) if a.out else HERE / "output" / f"{state.get('run_id') or src.parent.name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = page_data(state)
    out.write_text(_page(data), encoding="utf-8")
    tors = data["tornadoes"]
    dx = float(state.get("dx") or state.get("grid", {}).get("dx") or 1000.0)
    counts = {r: sum(t["rating"] == r for t in tors) for r in RATINGS}
    lower = sum(RATINGS.index(t["rating"]) < RATINGS.index(t["true_rating"]) for t in tors)
    print(f"{len(tors)} tornado tracks from {len(state['uh_points'])} UH points ({dx / 1000:g} km grid), "
          f"rated by survey: " + ", ".join(f"{r} {n}" for r, n in counts.items() if n)
          + f" ({lower} below their true strength, {sum(len(t['dis']) for t in tors)} damage indicators)")
    print("Map:", out)
    if not a.no_open:
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
