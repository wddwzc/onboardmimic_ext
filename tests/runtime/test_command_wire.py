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


if __name__ == '__main__':
    unittest.main()
