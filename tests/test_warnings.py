import datetime as dt
import re
import unittest
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from arhtmodelviewer import geo
from arhtmodelviewer.warnings_auto import WarningCenter, MS_MPH, WHO, ACTIONS, IMPACTS, _inside


def warning_center():
    sim = SimpleNamespace(settings={'seed': 731}, engine=SimpleNamespace(t=7200., note=lambda *a: None),
                          env=SimpleNamespace(towns=np.empty((0, 3))), storm_scale=lambda x,y: 1.)
    center = WarningCenter(sim)
    center.rm = (10., 5.)
    return center


def storm(mph=60., hail=1., twind=0.):
    return dict(storm=1, x=0., y=0., tx=0., ty=0., cx=0., cy=0., vx=10., vy=5.,
                wind=mph/MS_MPH, hail=hail, twind=twind, tornado=twind>0, vrot=20., uh=0., w=40., age=1800.,
                observed=twind>0, sev_obs=False, report=None)


class WarningTests(unittest.TestCase):
    def test_http_feed_remains_valid_with_long_history_and_fast_upgrades(self):
        from arhtmodelviewer import server
        c = warning_center()
        for i in range(500):
            now = 1700000000. + i * .01
            c._issue('SVR', ['destructive'], storm(90.,2.75), i*60., now)
            c._end(c.items[-1], now + .005)
        c.items[123]['wall0'] = float('nan')
        c.sim.warnings, c.sim.proj = c, geo.Lambert(35.2,-97.6)
        c.sim.start_ms, c.sim.speed = 925774200000., 100.
        http = ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        thread = threading.Thread(target=lambda: http.serve_forever(poll_interval=.01),daemon=True)
        with patch.object(server.APP,'sim',c.sim):
            thread.start()
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{http.server_port}/poll/warnings.txt',timeout=5) as response:
                    self.assertEqual(response.status,200)
                    text=response.read().decode()
                ranges=re.findall(r'^TimeRange: (\S+) (\S+)$',text,re.M)
                self.assertEqual(len(ranges),499)
                self.assertEqual(text.count('\nEnd:'),998)
                for begin,end in ranges: self.assertLess(begin,end)
                for line in text.splitlines():
                    if line.startswith('Line: '): self.assertEqual(line.count('"'),2)
                self.assertIn('DAMAGE THREAT...DESTRUCTIVE',text)
            finally:
                http.shutdown(); http.server_close(); thread.join(2)

    def test_short_warning_lifetimes_keep_valid_second_resolution_ranges_late_in_run(self):
        c = warning_center()
        c._issue('SVR', [], storm(), 600., 1700000000.1)
        c._end(c.items[0], 1700000000.4)
        c._issue('SVR', ['destructive'], storm(90., 2.75), 7100., 1700000100.2)
        with patch('arhtmodelviewer.warnings_auto.time.time', return_value=1700000105.3):
            text = c.placefile(geo.Lambert(35.2,-97.6), 925774200., 80.)
        ranges = re.findall(r'^TimeRange: (\S+) (\S+)$', text, re.M)
        self.assertEqual(len(ranges), 2)
        for begin, end in ranges:
            self.assertLess(dt.datetime.fromisoformat(begin), dt.datetime.fromisoformat(end), 'a fast upgrade must not emit an empty TimeRange')

    def test_one_corrupt_history_entry_does_not_break_the_entire_placefile(self):
        c = warning_center()
        for i in range(3):
            if c.items: c._end(c.items[-1], 1700000000.+i)    # each one over before the next, as the step loop does
            c._issue('SVR', [], storm(), i*600., 1700000000.+i)
        c.items[0]['poly'][0,0] = np.nan
        c.items[1]['wall0'] = float('nan')
        with patch('arhtmodelviewer.warnings_auto.time.time', return_value=1700000105.):
            text = c.placefile(geo.Lambert(35.2,-97.6),925774200.,80.)
        self.assertIn('.SV.W.0003.', text)
        self.assertNotIn('.SV.W.0001.', text)
        self.assertNotIn('.SV.W.0002.', text)
        self.assertEqual(text.count('TimeRange:'),1)
        self.assertFalse(re.search(r'^(?:nan|inf|-inf),', text, re.M))

    def test_hover_text_is_safe_for_quoted_placefile_fields(self):
        c = warning_center(); c._issue('SVR', [], storm(),7100.,1700000000.)
        c.items[0]['hazard'] = 'large 2" hail\nstrong wind'
        text = c.placefile(geo.Lambert(35.2,-97.6),925774200.,80.)
        for line in text.splitlines():
            if line.startswith('Line: '): self.assertEqual(line.count('"'),2)
        self.assertNotIn('\nstrong wind',text)

    def test_hazards_explain_wind_hail_and_tornado_intensity(self):
        cases=[('SPS',storm(45.,.5),[],['wind gusts up to 45 mph','half inch hail']),
               ('SVR',storm(60.,1.),[],['60 mph wind gusts','quarter size hail']),
               ('SVR',storm(75.,1.75),['considerable'],['75 mph wind gusts','golf ball size hail']),
               ('SVR',storm(90.,2.75),['destructive'],['90 mph wind gusts','baseball size hail']),
               ('TOR',storm(70.,1.,55.),['observed','PDS'],['damaging tornado','quarter size hail']),
               ('TOR',storm(90.,2.75,80.),['observed','emergency'],['deadly tornado','baseball size hail'])]
        for kind,s,tags,words in cases:
            with self.subTest(kind=kind,tags=tags):
                text=WarningCenter._hazard(kind,s,tags).lower()
                for word in words: self.assertIn(word,text)

    def test_warning_details_include_impact_and_source_without_changing_classification(self):
        c=warning_center(); s=storm(90.,2.75)
        before=c._product(s)
        c._issue('SVR',['destructive'],s,7100.,1700000000.)
        text=c.placefile(geo.Lambert(35.2,-97.6),925774200.,80.)
        self.assertIn('DAMAGE THREAT...DESTRUCTIVE',text)
        self.assertIn('IMPACT...',text)
        self.assertIn('SOURCE...',text)
        payload=c.to_json()[0]
        self.assertIn('impact',payload); self.assertIn('source',payload)
        self.assertEqual(c._product(s),before)
        self.assertEqual(payload['code'],'SVRD')


    def test_hover_text_is_the_nws_product_with_counties_office_and_local_time(self):
        proj = geo.Lambert(35.2, -97.6)
        c = warning_center(); c.sim.proj = proj
        x, y = proj.fwd(35.30, -97.55)                       # just southwest of Moore, OK
        s = storm(75., 1.75, 65.)
        s.update(tx=float(x), ty=float(y), cx=float(x), cy=float(y), vx=10., vy=10.)
        c._issue('TOR', ['observed', 'PDS'], s, 7200., 1700000000.)
        text = c.placefile(proj, 1779300000., 80.)            # 2026-05-20, daylight time
        for part in ('/O.NEW.KOUN.TO.W.0001.', 'BULLETIN - EAS ACTIVATION REQUESTED', 'National Weather Service Norman OK',
                     ' PM CDT Wed May 20 2026', 'The National Weather Service in Norman has issued a',
                     'Cleveland County in central Oklahoma...', ' 5 miles southwest of Moore, moving northeast at 30 mph.',
                     WHO['TORP'], 'HAZARD...Damaging tornado and golf ball size hail.', 'Locations impacted include...',
                     'PRECAUTIONARY/PREPAREDNESS ACTIONS...', ACTIONS['TORP'], 'LAT...LON ', 'TIME...MOT...LOC ',
                     'TORNADO...OBSERVED', 'TORNADO DAMAGE THREAT...CONSIDERABLE', 'MAX HAIL SIZE...1.75 IN', '$$'):
            self.assertIn(part, text)
        self.assertNotIn('imulat', text)
        self.assertNotIn('odel', text)
        self.assertLessEqual(len(c.items[0]['poly']), 20)
        for line in text.splitlines():
            if line.startswith('Line: '): self.assertEqual(line.count('"'), 2)

    def test_the_same_warning_reads_the_same_on_every_refresh_in_the_nws_words(self):
        proj = geo.Lambert(35.2, -97.6)
        c = warning_center()
        for i in range(12):
            c._issue('TOR', [], dict(storm(70., 1., 40.), x=i * 60000., cx=i * 60000., tx=i * 60000.), 600. * i, 1700000000. + i)
        def bodies():
            text = c.placefile(proj, 925774200., 80.)
            return re.findall(r'^Line: 3, 0, "([^"]*)"$', text, re.M)
        first = bodies()
        self.assertEqual(len(first), 12)
        self.assertEqual(first, bodies(), 'the same warning reads the same on every refresh')
        for b in first:
            self.assertIn(ACTIONS['TOR'], b); self.assertIn(IMPACTS['TOR'], b); self.assertIn('SOURCE...Radar indicated rotation.', b)

    def test_warning_polygons_of_a_kind_never_overlap(self):
        c = warning_center()
        a = storm(70., 1.); c._issue('SVR', [], a, 7200., 1700000000.)
        b = dict(storm(70., 1.), storm=2, cx=45000., cy=22500., x=45000., y=22500.)    # just ahead of the first warning
        c._issue('SVR', [], b, 7200., 1700000001.)
        self.assertEqual(len(c.items), 2)
        from arhtmodelviewer.warnings_auto import _overlaps, _hull, _inside
        p, q = (np.asarray(w['poly']) for w in c.items)
        self.assertFalse(_overlaps(q, _hull(p)) and _overlaps(p, _hull(q)) and any(_inside(p, *v) for v in q))
        self.assertTrue(_inside(q, 45000., 22500.), 'the second storm is still inside its own warning')
        inside = dict(storm(70., 1.), storm=3, cx=1000., cy=500.)        # a storm inside the first warning: covered by it
        c._issue('SVR', [], inside, 7200., 1700000002.)
        self.assertEqual(len(c.items), 2)
        tor = dict(storm(70., 1., 40.), storm=4); c._issue('TOR', [], tor, 7200., 1700000003.)
        self.assertEqual(c.items[-1]['kind'], 'TOR', 'a tornado warning may sit inside a severe thunderstorm warning')

class MergedWarningTests(unittest.TestCase):
    @staticmethod
    def svr(sid, x, y):
        return dict(storm(65., 1.), storm=sid, vrot=0., x=x, y=y, tx=x, ty=y, cx=x, cy=y)

    @staticmethod
    def step(c, t, *storms):
        c._assess = lambda fields, tt: list(storms)
        c._last = -1e9
        c.step({}, t)

    def test_neighbouring_storms_share_one_polygon_and_distant_ones_get_their_own(self):
        c = warning_center()
        self.step(c, 7200., self.svr(1, 0., 0.), self.svr(2, 10000., -10000.), self.svr(3, 0., -90000.))
        live = [w for w in c.items if w['active']]
        self.assertEqual(sorted(sorted(w['storms']) for w in live), [[1, 2], [3]])
        shared = next(w for w in live if len(w['storms']) == 2)
        self.assertTrue(_inside(np.asarray(shared['poly']), 0., 0.) and _inside(np.asarray(shared['poly']), 10000., -10000.))

    def test_a_long_line_of_storms_is_warned_in_several_polygons_of_a_warnings_size(self):
        from arhtmodelviewer.warnings_auto import MERGE_AREA, _area
        c = warning_center()
        line = [self.svr(i + 1, 0., -20000. * i) for i in range(8)]       # 140 km of storms, 20 km apart
        self.step(c, 7200., *line)
        live = [w for w in c.items if w['active']]
        self.assertGreater(len(live), 1)
        self.assertLess(len(live), 8)
        self.assertEqual(sorted(i for w in live for i in w['storms']), list(range(1, 9)))
        self.assertTrue(all(_area(w['poly']) <= MERGE_AREA * 1.001 for w in live))

    def test_a_storm_at_the_edge_of_a_warning_covering_its_path_gets_no_sliver(self):
        c = warning_center()
        self.step(c, 7200., self.svr(2, 0., 0.))
        first = c.items[-1]
        ux, uy = 10. / 125. ** .5, 5. / 125. ** .5                   # the storms' motion
        behind = self.svr(1, -14000. * ux, -14000. * uy)                # just outside its back edge, the same path
        self.assertFalse(_inside(np.asarray(first['poly']), behind['cx'], behind['cy']))
        self.step(c, 7260., self.svr(2, 0., 0.), behind)
        live = [w for w in c.items if w['active']]
        self.assertEqual(len(live), 1, 'no sliver: one warning, reissued round both')
        self.assertEqual(sorted(live[0]['storms']), [1, 2])
        self.assertTrue(_inside(np.asarray(live[0]['poly']), behind['cx'], behind['cy']))

    def test_a_storm_coming_up_beside_a_warning_is_merged_into_it_with_a_few_straight_sides(self):
        c = warning_center()
        self.step(c, 7200., self.svr(1, 0., 0.))
        first = c.items[-1]
        beside = self.svr(2, 12000., -24000.)                          # outside it, 27 km off: a new cell on the flank
        self.assertFalse(_inside(np.asarray(first['poly']), beside['cx'], beside['cy']))
        self.step(c, 7260., self.svr(1, 0., 0.), beside)
        live = [w for w in c.items if w['active']]
        self.assertEqual(len(live), 1)
        self.assertFalse(first['active'], 'the old one is replaced')
        self.assertEqual(sorted(live[0]['storms']), [1, 2])
        self.assertLessEqual(len(live[0]['poly']), 6)

    def test_a_storm_away_from_any_warning_still_gets_its_piece_however_small(self):
        c = warning_center()
        s = self.svr(1, 0., 0.)
        whole = c._polygon('SVR', s)
        third = whole * [1., 1.]
        third[1:3] = whole[0] + (whole[1:3] - whole[0]) / 3.     # cut to about a third, with no warning beside it
        with patch.object(c, '_apart', return_value=third):
            c._issue('SVR', [], s, 7200., 1700000000.)
        self.assertEqual(len(c.items), 1, 'a storm is never left unwarned for a tidier map')

    def test_a_storm_covered_by_another_storms_warning_keeps_it_when_that_storm_moves_on(self):
        c = warning_center()
        self.step(c, 7200., self.svr(1, 0., 0.))
        first = c.items[-1]
        self.step(c, 7260., self.svr(1, 0., 0.), self.svr(2, 8000., 4000.))     # 2 comes up inside 1's warning
        self.assertEqual(len(c.items), 1)
        self.step(c, 7320., self.svr(1, 150000., 75000.), self.svr(2, 8000., 4000.))
        self.assertTrue(first['active'], 'storm 2 is still in it')
        self.assertTrue(any(w['active'] and w['storms'] == [1] for w in c.items if w is not first))

    def test_a_storm_leaving_a_shared_polygon_leaves_it_to_the_storms_still_inside(self):
        c = warning_center()
        self.step(c, 7200., self.svr(1, 0., 0.), self.svr(2, 10000., -10000.))
        shared = c.items[-1]
        self.step(c, 7260., self.svr(1, 150000., 75000.), self.svr(2, 10000., -10000.))
        self.assertTrue(shared['active'])
        self.assertEqual(shared['storms'], [2])
        self.assertTrue(any(w['active'] and w['storms'] == [1] for w in c.items if w is not shared))


class TornadoWarningIssueTests(unittest.TestCase):
    @staticmethod
    def step(c, t, *storms):
        c._assess = lambda fields, tt: list(storms)
        c._last = -1e9
        c.step({}, t)

    @staticmethod
    def tor(sid, x, y):
        return dict(storm(70., 1., 40.), storm=sid, x=x, y=y, tx=x, ty=y, cx=x, cy=y)

    def test_a_storm_near_another_storms_tornado_warning_does_not_end_it(self):
        c = warning_center()
        self.step(c, 600., self.tor(1, 0., 0.))
        first = c.items[-1]
        # 8 km to the side: inside TOR_SAME of the first warning's tornado, outside its polygon
        other = self.tor(2, -0.447 * 8000., 0.894 * 8000.)
        self.assertFalse(_inside(first['poly'], other['tx'], other['ty']))
        self.step(c, 660., self.tor(1, 600., 300.), other)
        live = [w for w in c.items if w['active'] and w['kind'] == 'TOR']
        self.assertTrue(first['active'])
        self.assertEqual(sorted(w['storm'] for w in live), [1, 2])

    def test_a_tornado_inside_another_warnings_notch_is_still_warned(self):
        c = warning_center()
        notch = np.array([[-20000., -20000.], [20000., -20000.], [20000., 20000.], [5000., 20000.], [5000., -5000.],
                          [-5000., -5000.], [-5000., 20000.], [-20000., 20000.]])        # a U, open to the north
        c.items.append(dict(id=99, kind='TOR', tags=[], storm=9, storms=[9], t0=0., t1=3000., wall0=0., wall1=None, active=True,
                            poly=notch, anchor=(-15000., -15000.), hazard=''))
        c._next = 100
        s = self.tor(1, 0., 10000.)                       # in the notch: outside the U, inside its outline
        self.assertFalse(_inside(notch, 0., 10000.))
        self.step(c, 600., s)
        self.assertTrue(any(w['active'] and w['kind'] == 'TOR' and w['storm'] == 1 for w in c.items))

    def test_a_warning_that_cannot_go_out_leaves_the_storms_lower_one_alone(self):
        c = warning_center()
        weak = dict(storm(45., .5), storm=1, vrot=0., cx=0., cy=10000., x=0., y=10000.)
        self.step(c, 600., weak)
        sps = c.items[-1]
        self.assertEqual((sps['kind'], sps['active']), ('SPS', True))
        notch = np.array([[-20000., -20000.], [20000., -20000.], [20000., 20000.], [5000., 20000.], [5000., -5000.],
                          [-5000., -5000.], [-5000., 20000.], [-20000., 20000.]])
        c.items.append(dict(id=99, kind='SVR', tags=[], storm=9, storms=[9], t0=0., t1=3000., wall0=0., wall1=None, active=True,
                            poly=notch, anchor=(-15000., -15000.), hazard=''))
        c._next = 100
        self.step(c, 660., dict(weak, wind=65. / MS_MPH, hail=1.))      # SVR now, but no room for it
        self.assertTrue(sps['active'])


if __name__=='__main__': unittest.main()


class WarningColorTests(unittest.TestCase):
    def setUp(self):
        import tempfile, pathlib
        from arhtmodelviewer import warnings_auto
        self.wa = warnings_auto
        self.dir = tempfile.TemporaryDirectory()
        self.file = pathlib.Path(self.dir.name) / 'config' / 'warning_colors.json'
        self.p = patch.object(warnings_auto, 'COLOR_FILE', self.file)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.dir.cleanup()

    def test_saved_colors_reach_the_placefile_and_reset_restores_nws(self):
        self.assertEqual(self.wa.colors(), self.wa.COLORS)
        got = self.wa.set_colors({'TOR': '#00ff80', 'SVR': [255, 255, 0]})
        self.assertEqual(got['TOR'], (0, 255, 128))
        self.assertEqual(got['SVR'], self.wa.COLORS['SVR'])
        c = warning_center()
        c._issue('TOR', [], storm(twind=40.), 600., 1700000000.)
        text = c.placefile(geo.Lambert(35.2, -97.6), 925774200., 80.)
        self.assertIn('Color: 0 255 128', text)
        self.assertEqual(self.wa.set_colors(None), self.wa.COLORS)
        self.assertFalse(self.file.exists())

    def test_a_violent_mesocyclone_gets_a_radar_indicated_tornado_warning_on_weaker_low_level_rotation(self):
        c = warning_center()
        ordinary = dict(storm(50., 1.), vrot=11., uh=600.)
        self.assertEqual(c._product(ordinary)[0], 'SVR')                         # Vrot under 12, no deep meso
        violent = dict(ordinary, uh=3300.)
        self.assertEqual(c._product(violent), ('TOR', ['radar indicated']))
        self.assertEqual(c._product(dict(violent, vrot=6.))[0], 'SVR')            # no low-level rotation: no TOR
        self.assertEqual(c._product(dict(violent, age=900.))[0], 'SVR')           # too young yet

    def test_a_spotter_report_makes_a_warning_observed_and_names_its_source(self):
        c = warning_center()
        unseen = dict(storm(70., 1., 55.), observed=False)
        self.assertEqual(c._product(unseen), ('TOR', ['radar indicated']))       # a tornado nobody has seen yet
        seen = dict(storm(70., 1., 55.), report={'who': 'Storm chaser', 'desc': 'cone tornado', 'kind': 'tornado'})
        self.assertEqual(c._product(seen), ('TOR', ['observed', 'PDS']))
        c._issue('TOR', ['observed', 'PDS'], seen, 7200., 1700000000.)
        self.assertEqual(c._source(c.items[-1]), 'Storm chasers confirmed tornado')
        hail = dict(storm(60., 1.75), vrot=0., sev_obs=True, report={'who': 'Trained spotter', 'desc': 'golf ball size hail (1.75 in)', 'kind': 'hail', 'hail': 1.75})
        kind, tags = c._product(hail)
        self.assertEqual(kind, 'SVR'); self.assertIn('observed', tags)
        self.assertGreater(c._rank_tags('SVR', ['observed']), c._rank_tags('SVR', []))   # observed: a new warning
        c._issue(kind, tags, hail, 7200., 1700000000.)
        self.assertEqual(c._source(c.items[-1]), 'Trained weather spotters reported golf ball size hail')

    def test_observed_pds_and_emergency_tornadoes_each_take_their_own_colour(self):
        self.wa.set_colors({'TORR': '#010101', 'TORP': '#020202', 'TORE': '#030303'})
        for tags, rgb in ((['observed'], '1 1 1'), (['observed', 'PDS'], '2 2 2'), (['observed', 'emergency'], '3 3 3')):
            with self.subTest(tags=tags):
                c = warning_center()
                c._issue('TOR', tags, storm(twind=60.), 600., 1700000000.)
                text = c.placefile(geo.Lambert(35.2, -97.6), 925774200., 80.)
                self.assertIn(f'Color: {rgb}', text)
                for other in {'1 1 1', '2 2 2', '3 3 3'} - {rgb}:
                    self.assertNotIn(f'Color: {other}', text)

    def test_bad_colors_are_refused_and_a_damaged_file_falls_back(self):
        for bad in ({'TOR': '#12345'}, {'TOR': [0, 300, 0]}, {'XYZ': '#ffffff'}, {'TOR': [True, 0, 0]}):
            with self.assertRaises((ValueError, TypeError)):
                self.wa.set_colors(bad)
        self.file.parent.mkdir(parents=True)
        self.file.write_text('{"TOR": "not a colour", "SPS": [1, 2, 3]', encoding='utf-8')
        self.assertEqual(self.wa.colors(), self.wa.COLORS)
        self.file.write_text('{"TOR": "not a colour", "SPS": [1, 2, 3]}', encoding='utf-8')
        self.assertEqual(self.wa.colors()['SPS'], (1, 2, 3))
        self.assertEqual(self.wa.colors()['TOR'], self.wa.COLORS['TOR'])


if __name__ == '__main__':
    unittest.main()
