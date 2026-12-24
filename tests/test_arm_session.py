# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa

main = importlib.import_module("dora_openarm_mujoco.main")

QPOS = np.zeros(8, dtype=np.float32)


def command(name, **metadata):
    return {
        "type": "INPUT",
        "id": "command",
        "value": pa.array([name]),
        "metadata": metadata,
    }


def move(side, target, **metadata):
    return {
        "type": "INPUT",
        "id": f"move_position_{side}",
        "value": pa.array(np.full(8, target, dtype=np.float32)),
        "metadata": metadata,
    }


REQUEST = {"type": "INPUT", "id": "request_position", "metadata": {"timestamp": 5}}


def run(events, times=(), **kwargs):
    """Run the event loop over `events`.

    Return what it sent, in order, and the targets it wrote into the simulation.
    """
    node = MagicMock()
    node.__iter__.return_value = events
    with (
        patch.object(main, "_handle_arm") as handle_arm,
        patch.object(main, "_get_arm_qpos", return_value=QPOS),
        patch.object(main.time, "time_ns", side_effect=iter(times)),
    ):
        main._run_dora(
            node,
            None,
            None,
            None,
            None,
            threading.Lock(),
            threading.Event(),
            -1,
            [],
            **kwargs,
        )
    sent = [
        (call.args[0], call.args[1][0].as_py(), call.kwargs["metadata"])
        for call in node.send_output.call_args_list
    ]
    written = [
        (call.args[0], float(call.args[1][0])) for call in handle_arm.call_args_list
    ]
    return sent, written


class ArmSessionTests(unittest.TestCase):
    def test_arms_answer_only_between_start_and_stop(self):
        sent, written = run(
            [
                REQUEST,
                move("right", 0.5),
                command("start", timestamp=7, trace_id="a"),
                move("right", 0.25, start_epoch=1),
                # Of another session than the current one: not taken.
                move("left", 0.75, start_epoch=2),
                REQUEST,
                command("stop"),
                REQUEST,
                move("right", 0.5),
            ],
            # The target written, then the snapshot.
            times=[10, 100],
            start_on_startup=False,
        )

        stopped = [("status_right", "stopped"), ("status_left", "stopped")]
        self.assertEqual(
            [(name, value) for name, value, _ in sent],
            [
                *stopped,
                ("status_right", "started"),
                ("status_left", "started"),
                ("position_right", {"qpos": [0.0] * 8}),
                ("position_left", {"qpos": [0.0] * 8}),
                ("commanded_position_right", {"qpos": [0.25] * 8}),
                *stopped,
            ],
        )
        # A status carries the command's metadata but its timestamp, and the
        # session it tells of.
        self.assertEqual(sent[0][2], {"start_epoch": 0})
        self.assertEqual(sent[2][2], {"trace_id": "a", "start_epoch": 1})
        self.assertEqual(sent[4][2], {"start_epoch": 1, "observation_timestamp": 100})
        self.assertEqual(sent[7][2], {"start_epoch": 1})
        self.assertEqual(written, [("right", 0.25)])

    def test_the_last_accepted_target_comes_with_each_snapshot(self):
        sent, _ = run(
            [
                move("right", 0.25, start_epoch=1, timestamp=3, chunk_id=4),
                move("right", 0.5, start_epoch=1, timestamp=4, chunk_id=5),
                # Of another session than the current one: not taken.
                move("left", 0.75, start_epoch=2),
                REQUEST,
                command("start"),
                REQUEST,
            ],
            # The two targets written, then the two snapshots.
            times=[10, 20, 100, 200],
        )

        commanded = [item for item in sent if item[0].startswith("commanded_")]
        self.assertEqual(
            commanded,
            [
                (
                    "commanded_position_right",
                    {"qpos": [0.5] * 8},
                    {
                        "start_epoch": 1,
                        "chunk_id": 5,
                        "observation_timestamp": 100,
                        "dispatch_timestamp": 20,
                    },
                )
            ],
        )
        # A new session has no target until it takes a command.
        self.assertEqual(
            [name for name, _, _ in sent[-2:]], ["position_right", "position_left"]
        )
        self.assertEqual(sent[-1][2]["start_epoch"], 2)

    def test_quit_ends_the_session_and_the_node(self):
        sent, _ = run([command("quit", trace_id="q"), command("start")])

        self.assertEqual(
            [(name, value) for name, value, _ in sent],
            [
                ("status_right", "started"),
                ("status_left", "started"),
                ("status_right", "stopped"),
                ("status_left", "stopped"),
            ],
        )
        self.assertEqual(sent[2][2], {"trace_id": "q", "start_epoch": 1})
