"""Zero-pressure accumulation zone logic (no GPU)."""

from isaac_cells.control.accumulation import zone_run


def obs(blocked, eye, items, release):
    return {"zone_blocked": blocked, "zone_eye_item": eye, "zone_items": items, "release": release}


def test_queue_waits_one_per_zone():
    # items 1 and 2 waiting at the ends of zones 2 and 1, item 3 riding zone 0; downstream stopped
    run = zone_run(obs([False, True, True], [None, 2, 1], [[3], [2], [1]], False))
    assert run == [True, False, False]  # 3 moves up to zone 0's end; nothing else moves


def test_leaving_item_keeps_its_zone_running_and_release_drains_in_order():
    run = zone_run(obs([False, True, True], [None, 2, 1], [[], [2], [1]], True))
    assert run == [True, False, True]  # released: the end zone runs; zone 1 waits until item 1 is out
    # item 2 crossing into zone 2 (its centre is there) still blocks zone 1's eye: zone 1 keeps running
    run = zone_run(obs([False, True, False], [None, 2, None], [[], [], [2]], False))
    assert run == [True, True, True]
    # zone 2 has an item not at its eye yet: zone 1 holds its item
    run = zone_run(obs([False, True, False], [None, 3, None], [[], [3], [2]], False))
    assert run == [True, False, True]
