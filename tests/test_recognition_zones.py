import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import config
from python_engine.face_quality import assess_quality, quality, FaceEvidence
from python_engine.identity_cache import returned_elsewhere
from python_engine.zone_store import ZoneStore
from python_engine.arcface_recognizer import ArcFaceRecognizer


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(0).integers(50,200,(200,200,3),dtype=np.uint8)
        self.face = SimpleNamespace(bbox=np.array([10,10,110,110]),det_score=.99,pose=np.zeros(3))

    def test_rejects_blur_dark_tiny_and_profile(self):
        self.assertTrue(quality(self.face,self.image,config))
        self.assertFalse(quality(self.face,np.full_like(self.image,120),config))
        self.assertFalse(quality(self.face,np.zeros_like(self.image),config))
        self.face.bbox = np.array([0,0,30,30])
        self.assertFalse(quality(self.face,self.image,config))
        # A 45-pixel face can only confirm somebody with a stronger score.
        self.face.bbox = np.array([10,10,55,55])
        small = assess_quality(self.face,self.image,config)
        self.assertTrue(small['small'])
        self.assertEqual(small['match_threshold'], config.FACE_SMALL_MATCH_THRESHOLD)
        self.assertFalse(quality(self.face,self.image,config,enrollment=True))
        # A near-profile turn beyond FACE_MAX_MATCH_POSE is never matched.
        self.face.bbox = np.array([10,10,110,110]); self.face.pose[1] = 85
        self.assertFalse(quality(self.face,self.image,config))
        # A 70-degree side view may be matched live, but only with the stronger
        # side-view score, and it is never accepted as an enrollment photo.
        self.face.pose[1] = 70
        side = assess_quality(self.face,self.image,config)
        self.assertTrue(side['side'])
        self.assertEqual(side['match_threshold'], config.FACE_SIDE_MATCH_THRESHOLD)
        self.assertFalse(quality(self.face,self.image,config,enrollment=True))

    def test_two_very_strong_matches_are_enough_but_mixed_ones_need_three(self):
        evidence = FaceEvidence(); box = [0,0,100,100]
        self.assertEqual(evidence.confirm('a',[(box,'S1',True)],0,now=0),[False])
        self.assertEqual(evidence.confirm('a',[(box,'S1',True)],0,now=.2),[True])
        self.assertEqual(evidence.confirm('b',[(box,'S1',True)],0,now=0),[False])
        self.assertEqual(evidence.confirm('b',[(box,'S1',False)],0,now=.2),[False])
        self.assertEqual(evidence.confirm('b',[(box,'S2',True)],0,now=.4),[False])  # someone else: start again

    def test_name_is_dropped_when_a_track_returns_somewhere_else(self):
        last = {'bbox':[300,100,600,600],'time':10.0}
        self.assertTrue(returned_elsewhere(last,[380,150,450,330],12.5))    # next person, far away
        self.assertFalse(returned_elsewhere(last,[310,110,605,600],12.5))   # hidden for a moment, same seat
        self.assertFalse(returned_elsewhere(last,[380,150,450,330],10.5))   # no gap
        self.assertFalse(returned_elsewhere(None,[0,0,10,10],12.5))
        # Left at the right edge, the next person enters at the same spot.
        edge = {'bbox':[640,120,799,595],'time':10.0}
        self.assertTrue(returned_elsewhere(edge,[645,120,799,595],12.5,frame_width=800))
        self.assertFalse(returned_elsewhere(edge,[645,120,799,595],10.5,frame_width=800))
        self.assertFalse(returned_elsewhere(last,[310,110,605,600],12.5,frame_width=800))
        close_up = {'bbox':[0,20,799,599],'time':10.0}  # fills the picture: same person
        self.assertFalse(returned_elsewhere(close_up,[2,20,799,599],12.5,frame_width=800))

    def test_face_without_an_embedding_does_not_lose_the_other_faces(self):
        image = np.random.default_rng(0).integers(50,200,(300,300,3),dtype=np.uint8)
        def face(box, emb): return SimpleNamespace(bbox=np.array(box,float),det_score=.99,pose=np.zeros(3),embedding=emb)
        r = object.__new__(ArcFaceRecognizer)
        r.inference_lock = r.gallery_lock = __import__('threading').RLock(); r.evidence = FaceEvidence(); r.gallery_version = 0
        r.known_embeddings = {}; r.known_names = {}; r.known_roles = {}; r.valid_until = {}; r.emb_matrix = None; r.emb_ids = []
        r._detect_faces = lambda *a: [face([10,10,50,50],None), face([100,100,200,200],np.ones(512))]
        self.assertEqual(len(r.detect_and_recognize(image)), 1)

    def test_temporal_evidence_isolated_reset_and_one_to_one(self):
        evidence = FaceEvidence(); box = [0,0,100,100]
        self.assertEqual(evidence.confirm('a',[(box,'S1')],0,now=0),[False])
        self.assertEqual(evidence.confirm('a',[(box,'S1')],0,now=.4),[False])
        self.assertEqual(evidence.confirm('b',[(box,'S1')],0,now=.5),[False])
        self.assertEqual(evidence.confirm('a',[(box,'S1'),(box,'S1')],0,now=.8),[True,False])
        self.assertEqual(evidence.confirm('a',[(box,'S2')],0,now=1),[False])
        self.assertEqual(evidence.confirm('a',[(box,'S2')],1,now=1.2),[False])
        self.assertEqual(evidence.confirm('a',[(box,'S2')],1,now=4),[False])

    def test_walking_face_is_confirmed_without_box_overlap(self):
        steps = [[0,0,100,100],[110,0,210,100],[220,0,320,100]]
        evidence = FaceEvidence()
        self.assertEqual([evidence.confirm('a',[(b,'S1')],0,now=i*.2)[0] for i,b in enumerate(steps)],[False,False,True])
        # A different name in between never helps either person.
        evidence = FaceEvidence()
        self.assertEqual([evidence.confirm('a',[(b,n)],0,now=i*.2)[0] for i,(b,n) in enumerate(zip(steps,('S1','S2','S1')))],[False]*3)
        # Neither does the same name far away or at a very different size.
        for jump in ([600,0,700,100],[60,0,300,240]):
            evidence = FaceEvidence()
            evidence.confirm('a',[(steps[0],'S1')],0,now=0); evidence.confirm('a',[(steps[0],'S1')],0,now=.2)
            self.assertEqual(evidence.confirm('a',[(jump,'S1')],0,now=.4),[False])

    def test_crop_coordinates_and_deduplication(self):
        rec = ArcFaceRecognizer.__new__(ArcFaceRecognizer)
        rec.crop_times = {}; rec.app = Mock()
        cropped = SimpleNamespace(bbox=np.array([10,20,70,80],dtype=float))
        rec.app.get.side_effect = [[],[cropped]]
        faces = rec._detect_faces(self.image,'a',[[80,80,150,190]])
        np.testing.assert_equal(faces[0].bbox,[80,90,140,150])
        rec.app.get.side_effect = [[cropped]]
        self.assertEqual(len(rec._detect_faces(self.image,'a',[[80,80,150,190]])),1)
        self.assertEqual(rec.app.get.call_count,3)


class ZoneTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(); self.addCleanup(self.directory.cleanup)
        self.path = str(Path(self.directory.name)/'zones.json')
        self.settings = SimpleNamespace(CAMERA_SOURCES={'a':0,'b':1},DETECTION_ZONE={},BEHAVIOR_RESTRICTED_ZONES={})
        self.store = ZoneStore(self.settings,self.path)
        self.value = {'recognition':[.1,.2,.8,.9],'restricted':[{'id':'door','name':'Door','box':[.2,.3,.4,.5],'dwell_seconds':2,'access':'closed'}]}

    def test_persistence_isolation_and_clear(self):
        self.store.save('a',self.value)
        self.assertEqual(self.store.get('b'),{'recognition':None,'restricted':[]})
        copy = self.store.get('a'); copy['restricted'].clear()
        self.assertEqual(len(self.store.get('a')['restricted']),1)
        restored = ZoneStore(self.settings,self.path)
        self.assertEqual(restored.get('a'),self.value)
        for partial in ({}, {'zones': 'x'}, {'restricted': []}, {'recognition': None}):
            before = restored.get('a')
            with self.assertRaises(ValueError):
                restored.save('a', partial)
            self.assertEqual(restored.get('a'), before)
        restored.save('a',{'recognition':None,'restricted':[]})
        self.assertIsNone(self.settings.DETECTION_ZONE['a'])

    def test_invalid_boxes_and_unknown_camera_do_not_write(self):
        for box in ([0,0,2,1],[.5,0,.2,1],[0,0,float('nan'),1],[True,0,1,1]):
            with self.assertRaises(ValueError):
                self.store.save('a',{'recognition':box})
        with self.assertRaises(ValueError): self.store.save('other',self.value)
        self.assertFalse(Path(self.path).exists())

    def test_failed_disk_write_preserves_active_and_saved_configuration(self):
        self.store.save('a',self.value)
        with patch('python_engine.zone_store.os.replace',side_effect=OSError('disk unavailable')):
            with self.assertRaises(OSError): self.store.save('a',{'recognition':None,'restricted':[]})
        self.assertEqual(self.store.get('a'),self.value)
        self.assertEqual(self.settings.DETECTION_ZONE['a'],self.value['recognition'])
        self.assertEqual(json.loads(Path(self.path).read_text())['a'],self.value)

    def test_api_validation_local_access_and_reset(self):
        from python_engine import engine_api
        with patch.object(engine_api,'zone_store',self.store), patch.object(engine_api.behavior_monitor,'reset_camera') as reset:
            client = engine_api.app.test_client()
            self.assertEqual(client.put('/zones/a',json=self.value).status_code,200)
            reset.assert_called_once_with('a')
            self.assertEqual(client.get('/zones/a').json['data'],self.value)
            self.assertEqual(client.put('/zones/a',json={'recognition':[0,0,4,1]}).status_code,400)
            self.assertEqual(client.put('/zones/a',json=self.value,environ_base={'REMOTE_ADDR':'10.0.0.1'}).status_code,403)


if __name__ == '__main__':
    unittest.main()
