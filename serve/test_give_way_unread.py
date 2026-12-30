# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""A long prompt read gives way by what a waiting request still has to read, not by how long its prompt is: the next turn
of a long conversation reads a few tokens and must not wait for another client's first read (upstream #11324).

    python -m unittest serve.test_give_way_unread -v
"""
import threading
import time
import unittest

from serve.test_admit_order import engine_without_process

CHAT = list(range(1000, 3000))          # a conversation of 2,000 tokens; its next turn adds 20
TURN = CHAT + list(range(20))
OTHER = list(range(5000, 7020))         # another prompt of the same length that no slot holds


class UnreadTokens(unittest.TestCase):
    def setUp(self):
        e = self.e = engine_without_process(3)
        e.slot_held, e.slot_used, e.slot_key = [[], list(CHAT), []], [0.0] * 3, [None] * 3
        e.slot_order, e.slot_group, e.slot_groups = [0, 1, 2], [0, 0, 0], 1
        self.cancel, self.waiter = threading.Event(), None
        self.addCleanup(self.stop)

    def waits(self, ids, text=True, **kw):
        """`ids` waits for the control lines, which another request has: the entry _take_control makes."""
        self.stop()
        self.e.ctl.acquire()
        gen = self.e._take_control(self.cancel, len(ids), text_ids=list(ids) if text else None, **kw)
        self.waiter = threading.Thread(target=lambda: list(gen), daemon=True)
        self.waiter.start()
        end = time.monotonic() + 10
        while not self.e.wait_lens and time.monotonic() < end:
            time.sleep(0.001)
        self.assertEqual(len(self.e.wait_lens), 1)

    def stop(self):
        """The waiting request leaves, and the lines are given back."""
        if self.waiter is not None:
            self.cancel.set()
            self.waiter.join(10)
            self.assertEqual(self.e.wait_lens, [])
            self.e.ctl.release()
        self.cancel, self.waiter = threading.Event(), None

    def test_the_next_turn_counts_with_its_new_tokens(self):
        self.waits(TURN, new=True)
        self.assertTrue(self.e._shorter_waiting(3000))
        self.assertTrue(self.e._shorter_waiting(40))
        self.assertFalse(self.e._shorter_waiting(39))
        self.assertFalse(any(self.e.slot_busy))

    def test_a_prompt_no_slot_holds_counts_whole(self):
        self.waits(OTHER)
        self.assertFalse(self.e._shorter_waiting(3000))
        self.assertTrue(self.e._shorter_waiting(4040))

    def test_the_slot_is_looked_at_when_the_decision_is_made(self):
        self.waits(TURN)
        self.assertTrue(self.e._shorter_waiting(3000))
        self.e.slot_busy[1] = True                          # another request took it
        self.assertFalse(self.e._shorter_waiting(3000))
        self.e.slot_busy = [True] * 3                       # ... or all of them
        self.assertFalse(self.e._shorter_waiting(3000))
        self.e.slot_busy = [False] * 3
        self.e.slot_held[1] = list(OTHER)                   # ... or overwrote the conversation
        self.assertFalse(self.e._shorter_waiting(3000))

    def test_a_solo_read_that_would_take_the_conversations_slot(self):
        """A solo read that gives way needs a slot for its own part.  When that is the slot of the conversation, the
        next turn would be read whole."""
        reader = (list(range(9000, 12000)), None)
        self.waits(TURN)
        self.e.slot_busy[2] = True
        self.e.slot_held[0] = list(OTHER)                   # both free slots hold a conversation; the older one is taken
        self.e.slot_used[0], self.e.slot_used[1] = 1.0, 2.0
        self.assertTrue(self.e._shorter_waiting(3000, reader=reader))
        self.e.slot_used[0], self.e.slot_used[1] = 2.0, 1.0
        self.assertFalse(self.e._shorter_waiting(3000, reader=reader))
        self.assertEqual(self.e.slot_busy, [False, False, True])

    def test_requests_that_count_whole(self):
        self.waits(TURN, text=False)                        # pictures: equal ids do not mean equal pictures
        self.assertFalse(self.e._shorter_waiting(3000))
        self.waits(TURN, after_epoch=0)                     # its read gave way: the slot it holds is its own
        self.assertFalse(self.e._shorter_waiting(3000))


if __name__ == "__main__":
    unittest.main()
