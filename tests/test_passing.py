from tactiq.analysis import match
from tactiq.tactics import passing


def test_completed_passes_recovered_from_positions(sim, folder):
    d = match.load_folder(folder)
    b = passing.fill_ball(d["ball"], d["fps"])
    spells = passing.control(d["pos"], b, d["fps"])
    found = passing.passes_from_spells(spells, b, d["fps"], {0: True, 1: False})
    truth = {(p.from_player, p.receiver) for p in sim.passes if p.complete}
    got = [(p.from_id, p.to_id) for p in found if p.complete]
    hits = sum(1 for g in got if g in truth)
    assert len(truth) > 20
    assert hits / len(truth) >= 0.9  # recall
    assert hits / max(1, len(got)) >= 0.9  # precision


def test_network_counts_add_up(analysis):
    for t in ("0", "1"):
        net = analysis["match"]["networks"][t]
        completed = analysis["match"]["teams"][t]["passing"]["completed"]
        assert net["passes"] == completed
        assert sum(e["passes"] for e in net["edges"]) + net["passes_left_out"] == completed
