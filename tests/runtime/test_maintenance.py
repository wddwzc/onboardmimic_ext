import threading
import unittest

from onboardmimic.backends.sonic.adapter import SonicBackend, parse_boot_pose
from onboardmimic.core.lifecycle import maintenance_controls
from onboardmimic.robots.unitree_g1.boot_height import stand_block_reason
from tests.fixtures import NativeLifecycle


class Process:
    pid = 7
    code = None
    kills = 0

    def poll(self):
        return self.code

    def kill(self):
        self.kills += 1
        self.code = -9

    def wait(self, timeout):
        return self.code


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.logs = ''
        self.launches = 0
        self.proc = None

        def launch():
            self.launches += 1
            self.proc = Process()
            return self.proc

        self.g = NativeLifecycle([0.] * 29, launch, lambda: self.logs, lambda: None, clock=lambda: self.now)
        self.seq = 0
        self.g.ingest('rt/lowstate', {'motor_state': [{'q': 0., 'dq': 0., 'motorstate': 0} for _ in range(29)]})
        self.g.ingest('rt/secondary_imu', {'quaternion': [1., 0., 0., 0.]})

    def packet(self, **kw):
        self.seq += 1
        return dict(client='test', seq=self.seq, epoch=self.g.epoch, ticket=self.g.ticket(), **kw)

    def test_button_phases(self):
        off = maintenance_controls(False, 2, 2, 1)
        self.assertFalse(off['maintenance_low_enabled'])
        hold = maintenance_controls(True, 2, 2, 0)
        self.assertTrue(hold['maintenance_low_enabled'])
        self.assertEqual(hold['maintenance_low_action'], 2)
        self.assertTrue(hold['maintenance_squat_enabled'])
        self.assertEqual(hold['maintenance_squat_action'], 3)
        self.assertFalse(hold['maintenance_relax_enabled'])
        rising = maintenance_controls(True, 9, 2, 0)
        self.assertFalse(rising['maintenance_low_enabled'])
        self.assertFalse(rising['maintenance_squat_enabled'])
        squat = maintenance_controls(True, 5, 0, 0)
        self.assertEqual(squat['maintenance_low_label'], '站起')
        self.assertEqual(squat['maintenance_low_action'], 6)
        self.assertTrue(squat['maintenance_relax_enabled'])
        relaxed = maintenance_controls(True, 7, 0, 0)
        self.assertEqual(relaxed['maintenance_squat_action'], 5)
        self.assertFalse(relaxed['maintenance_low_enabled'])
        ready = maintenance_controls(True, 0, 0, 1)
        self.assertTrue(ready['maintenance_low_enabled'])
        self.assertEqual(ready['maintenance_low_action'], 1)

    def test_status_forwards_debug_fields(self):
        decoded = SonicBackend().decode_status('g1_debug', {
            'encoder_mode': 0, 'play': True, 'low_torque': 2, 'low_torque_ready': 0,
            'low_torque_reason': '', 'maintenance_phase': 2, 'maintenance_reason': '低扭保持'})
        self.g.ingest('g1_debug', {
            'encoder_mode': 0, 'play': True, 'low_torque': 2, 'low_torque_ready': 0,
            'maintenance_phase': 2, 'maintenance_reason': '低扭保持'})
        self.assertEqual(decoded['maintenance_phase'], 2)
        self.assertEqual(self.g.status()['maintenance_phase'], 2)
        self.assertEqual(self.g.status()['maintenance_hint'], '低扭保持')

    def test_squat_boot_becomes_active_without_start(self):
        self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.logs = 'Init Done (maintenance pose)\nCONTROL armed'
        self.g.tick()
        self.assertEqual(self.g.phase, 'active')
        self.assertEqual(self.proc.kills, 0)
        self.assertFalse(self.g.start_pending)

    def test_stand_boot_still_rejects_unrequested_arm(self):
        self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.logs = 'CONTROL armed'
        self.g.tick()
        self.assertEqual(self.proc.kills, 1)

    def test_low_pelvis_blocks_stand_launch(self):
        self.g.physical = True
        self.g.backend.stand_boot_block = lambda: '骨盆高度低于 0.4 m'
        with self.assertRaises(ValueError):
            self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.assertEqual(self.launches, 0)
        self.assertEqual(self.g.phase, 'stopped')

    def test_height_check_does_not_hold_the_feedback_lock(self):
        acquired = {}

        def block():
            def try_lock():
                ok = self.g.lock.acquire(timeout=0.3)
                acquired['ok'] = ok
                if ok:
                    self.g.lock.release()
            worker = threading.Thread(target=try_lock)
            worker.start()
            worker.join()
            return ''

        self.g.physical = True
        self.g.backend.stand_boot_block = block
        self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.assertTrue(acquired.get('ok'))
        self.assertEqual(self.launches, 1)
        self.assertEqual(self.g.phase, 'loading')

    def test_squat_boot_skips_height_check(self):
        self.g.physical = True
        self.g.backend.stand_boot_block = lambda: ''
        self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.assertEqual(self.launches, 1)

    def test_maintenance_requires_active_controller(self):
        with self.assertRaises(ValueError):
            self.g.request('/api/controller', self.packet(action='maintenance', maintenance_action=3))
        self.assertIsNone(self.g.maintenance_burst)

    def test_infer_entry_blocked_while_holding(self):
        self.g.request('/api/controller', self.packet(action='prepare_pose'))
        self.logs = 'Init Done'
        self.g.request('/api/controller', self.packet(action='start_policy'))
        self.logs += '\nCONTROL armed\nBumpless policy handoff complete'
        self.g.tick()
        self.g.ingest('g1_debug', {
            'encoder_mode': 0, 'play': True, 'token_hz': 25,
            'maintenance_phase': 2, 'low_torque': 2})
        with self.assertRaises(ValueError):
            self.g.request('/api/controller', self.packet(action='select_infer'))

    def test_pose_parser_and_height_reason(self):
        self.assertEqual(parse_boot_pose('boot_pose: squat\n'), 'squat')
        self.assertEqual(parse_boot_pose(''), 'stand')
        self.assertEqual(stand_block_reason(None), '没有有限的骨盆高度')
        self.assertEqual(stand_block_reason(0.2), '骨盆高度低于 0.4 m')
        self.assertEqual(stand_block_reason(0.4), '')


if __name__ == '__main__':
    unittest.main()
