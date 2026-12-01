import json
import unittest

from onboardmimic.backends.sonic.wire import HEADER_SIZE, build_command_message


def header_fields(message):
    raw = message[len(b'command'):len(b'command') + HEADER_SIZE]
    header = json.loads(raw.split(b'\x00', 1)[0])
    return [field['name'] for field in header['fields']]


class CommandWireTest(unittest.TestCase):
    def test_legacy_command_keeps_three_fields(self):
        message = build_command_message(True, False, True)
        self.assertTrue(message.startswith(b'command'))
        self.assertEqual(header_fields(message), ['start', 'stop', 'planner'])
        payload = message[len(b'command') + HEADER_SIZE:]
        self.assertEqual(payload, bytes([1, 0, 1]))

    def test_infer_levels_are_optional_suffix(self):
        message = build_command_message(True, False, True, infer=True, infer_execute=False)
        self.assertEqual(
            header_fields(message),
            ['start', 'stop', 'planner', 'infer', 'infer_execute'])
        payload = message[len(b'command') + HEADER_SIZE:]
        self.assertEqual(payload, bytes([1, 0, 1, 1, 0]))

    def test_infer_freeze_is_optional_suffix(self):
        message = build_command_message(
            True, False, True, infer=True, infer_execute=True, infer_freeze=True)
        self.assertEqual(
            header_fields(message),
            ['start', 'stop', 'planner', 'infer', 'infer_execute', 'infer_freeze'])
        payload = message[len(b'command') + HEADER_SIZE:]
        self.assertEqual(payload, bytes([1, 0, 1, 1, 1, 1]))

    def test_maintenance_fields_are_optional_suffix(self):
        import struct
        message = build_command_message(
            False, False, True, low_torque=1, maintenance_action=6, maintenance_seq=7)
        self.assertEqual(
            header_fields(message),
            ['start', 'stop', 'planner', 'low_torque', 'maintenance_action', 'maintenance_seq'])
        payload = message[len(b'command') + HEADER_SIZE:]
        self.assertEqual(payload[:3], bytes([0, 0, 1]))
        self.assertEqual(payload[3], 1)
        self.assertEqual(payload[4], 6)
        self.assertEqual(struct.unpack_from('<I', payload, 5)[0], 7)


if __name__ == '__main__':
    unittest.main()
