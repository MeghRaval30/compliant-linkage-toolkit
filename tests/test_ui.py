"""Tests for the page: its parameters, the bridge both versions call, and the local server.

The thing worth protecting is that the page stays a shell. Every number it shows has
to come from the same ``convert`` / ``simulate`` / ``build_scene`` path the command line
uses, the placeholder caveat has to reach the reader, and a mistake in a field has to
come back as a sentence rather than a Python error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from cmtool.core.graph import Linkage
from cmtool.ui import bridge
from cmtool.ui.model import (
    PRESETS,
    DesignParams,
    design_file,
    flexure_matrices,
    load_design,
    params_from_linkage,
    preset_params,
    safe_name,
    solve,
)
from cmtool.ui.server import find_port

pytestmark = pytest.mark.filterwarnings("ignore::cmtool.core.quantities.ProvisionalDataWarning")

STATIC = Path("src/cmtool/ui/static")

DEMO = {
    "ground_mm": 40.0,
    "input_mm": 32.0,
    "coupler_mm": 44.0,
    "output_mm": 36.0,
    "coupler_x_mm": 22.0,
    "coupler_y_mm": 38.0,
    "input_angle_deg": 90.0,
    "swing_deg": 22.0,
    "n_steps": 5,
    "name": "test_design",
}


def ask(name, payload=None):
    return json.loads(bridge.call(name, json.dumps(payload or {})))


class TestDesignParams:
    def test_rejects_a_loop_that_cannot_close(self):
        """The four-bar inequality, caught before a solver has to fail on it."""
        with pytest.raises(ValueError, match="cannot close"):
            DesignParams(ground_mm=200.0, input_mm=10.0, coupler_mm=10.0, output_mm=10.0).validate()

    def test_rejects_half_an_arc(self):
        with pytest.raises(ValueError, match="both arc ends"):
            DesignParams(arc_start_deg=80.0).validate()

    def test_rejects_an_unknown_solver(self):
        with pytest.raises(ValueError, match="unknown solvers"):
            DesignParams(solvers=["rigid", "magic"]).validate()

    def test_refuses_a_step_count_that_would_stall_the_page(self):
        with pytest.raises(ValueError, match="too slow to be interactive"):
            DesignParams(n_steps=400).validate()

    def test_ignores_unknown_keys_when_loading(self):
        """A design saved by a later version should still open."""
        assert DesignParams.from_dict(dict(DEMO, future_option="whatever")).ground_mm == 40.0

    def test_the_cache_key_tracks_every_parameter(self):
        first = DesignParams.from_dict(DEMO)
        second = DesignParams.from_dict(dict(DEMO, coupler_x_mm=23.0))
        assert first.cache_key != second.cache_key
        assert first.cache_key == DesignParams.from_dict(DEMO).cache_key

    def test_a_swing_is_centred_on_the_drawn_pose(self):
        """So the pose on screen is the one that gets printed, unstressed."""
        assert DesignParams.from_dict(DEMO).to_linkage().input_range_deg == (79.0, 101.0)

    def test_fits_an_arc_when_neither_swing_nor_arc_is_given(self):
        """There is no full-revolution default anywhere, including here."""
        start, end = DesignParams.from_dict(dict(DEMO, swing_deg=None)).to_linkage().input_range_deg
        assert 0.0 < abs(end - start) < 90.0

    def test_keeps_an_arc_that_was_given(self):
        params = DesignParams.from_dict(dict(DEMO, arc_start_deg=85.0, arc_end_deg=95.0))
        assert params.to_linkage().input_range_deg == (85.0, 95.0)

    @pytest.mark.parametrize(
        ("raw", "clean"),
        [
            ("a/b", "a_b"),
            ("../../x", "x"),
            ('q"\r\nX: 1', "q_X_1"),
            ("", "design"),
            (None, "design"),
        ],
    )
    def test_names_are_safe_to_use_as_file_names(self, raw, clean):
        """A slash used to crash the STL export; a quote used to reach a response header."""
        assert safe_name(raw) == clean


class TestPresets:
    @pytest.mark.parametrize("name", sorted(PRESETS))
    def test_every_preset_round_trips_to_its_own_geometry(self, name):
        """Editing a preset must start from the preset, not near it."""
        original = Linkage.from_json(design_file(name))
        rebuilt = preset_params(name).to_linkage()
        lengths = ("ground", "input", "coupler", "output")
        for body in lengths:
            assert rebuilt.link_length(body) == pytest.approx(original.link_length(body), abs=1e-5)
        assert rebuilt.input_range_deg == pytest.approx(original.input_range_deg, abs=1e-5)

    def test_presets_do_not_depend_on_the_working_directory(self, tmp_path, monkeypatch):
        """`cmtool ui` started from anywhere else used to have no examples."""
        monkeypatch.chdir(tmp_path)
        assert preset_params("demo_pair").ground_mm == pytest.approx(40.0)

    def test_one_preset_shows_what_failure_looks_like(self):
        result = solve(preset_params("short_crank"))
        assert result["feasibility"]["feasible"] is False
        assert "only 14.4 mm fits" in result["feasibility"]["why"]


class TestOpeningFiles:
    def test_a_saved_design_opens_as_itself(self):
        params = DesignParams.from_dict(DEMO)
        again = load_design(params.to_linkage().to_dict())
        for field in ("ground_mm", "input_mm", "coupler_mm", "output_mm", "swing_deg"):
            assert getattr(again, field) == pytest.approx(getattr(params, field), abs=1e-5)
        assert again.branch == params.branch

    @pytest.mark.parametrize("branch", [1, -1])
    def test_any_frame_and_pose_is_brought_into_the_page_frame(self, branch):
        """Files are not always drawn with A at the origin and D to its right."""
        linkage = Linkage.four_bar(
            ground_mm=60.0,
            input_mm=30.0,
            coupler_mm=55.0,
            output_mm=45.0,
            coupler_point_mm=(20.0, 40.0),
            input_angle_deg=70.0,
            input_range_deg=(70.0, 100.0),
            branch=branch,
        )
        plain = params_from_linkage(linkage)
        turned = linkage.to_dict()
        c, s = np.cos(0.6), np.sin(0.6)

        def move(p):
            return [c * p[0] - s * p[1] + 12.0, s * p[0] + c * p[1] - 7.0]

        for joint in turned["joints"].values():
            joint["xy_mm"] = move(joint["xy_mm"])
        turned["outputs"]["P"]["xy_mm"] = move(turned["outputs"]["P"]["xy_mm"])
        turned["input_range_deg"] = [a + float(np.degrees(0.6)) for a in (70.0, 100.0)]
        moved = load_design(turned)
        assert plain.branch == moved.branch == branch
        assert plain.input_angle_deg == pytest.approx(85.0)
        for field in ("ground_mm", "coupler_mm", "coupler_x_mm", "coupler_y_mm", "input_angle_deg"):
            assert getattr(moved, field) == pytest.approx(getattr(plain, field), abs=1e-4)

    def test_other_files_are_refused_in_words(self):
        for junk in ({"a": 1}, [1, 2], {"joints": {}, "bodies": [{}]}):
            reply = json.loads(bridge.call("load", json.dumps(junk)))
            assert reply["ok"] is False
            assert "Traceback" not in reply["error"]


@pytest.fixture(scope="module")
def solved():
    return solve(DesignParams.from_dict(DEMO))


class TestSolve:
    def test_returns_a_scene_the_viewer_could_draw(self, solved):
        scene = solved["scene"]
        assert len(scene["input_angles_deg"]) == DEMO["n_steps"]
        assert set(scene["models"]) == {"rigid", "prbm", "fea"}
        assert scene["models"]["fea"]["frames"]

    def test_the_as_printed_pose_reads_zero(self, solved):
        """It used to be counted from the start of the swing and labelled 'as printed'."""
        sweep = solved["scene"]["input_sweep_deg"]
        assert sweep[len(sweep) // 2] == pytest.approx(0.0, abs=1e-9)
        assert sweep[0] == pytest.approx(-11.0)

    def test_names_the_binding_joint_and_says_why(self, solved):
        f = solved["feasibility"]
        assert f["binding_joint"] in solved["scene"]["joints"]
        assert f["why"].startswith(f"Joint {f['binding_joint']}")
        assert f["joints"][f["binding_joint"]]["utilisation"] == pytest.approx(f["max_utilisation"])

    def test_the_two_models_sit_side_by_side(self, solved):
        both = solved["comparison"]
        assert both["prbm"]["peak_torque_nmm"] == pytest.approx(
            both["fea"]["peak_torque_nmm"], rel=0.05
        )
        assert both["prbm"]["path_offset_max_mm"] == pytest.approx(0.0, abs=1e-9)

    def test_the_placeholder_caveat_reaches_the_payload(self, solved):
        """Captured warnings must surface on the page, not vanish into the server."""
        assert solved["is_physical"] is False
        assert any("allowable_strain" in p for p in solved["placeholders"])
        assert any("PLACEHOLDER" in w for w in solved["warnings"])

    def test_typed_material_values_are_used_and_still_not_called_physical(self, solved):
        own = solve(DesignParams.from_dict(dict(DEMO, youngs_modulus_mpa=1750.0)))
        ratio = own["comparison"]["fea"]["peak_torque_nmm"]
        assert ratio == pytest.approx(solved["comparison"]["fea"]["peak_torque_nmm"] / 2, rel=1e-6)
        everything = solve(
            DesignParams.from_dict(
                dict(DEMO, youngs_modulus_mpa=2000.0, allowable_strain=0.01, thickness_mm=0.6)
            )
        )
        assert everything["placeholders"] == []
        assert everything["is_physical"] is False
        assert "unverified user values" in everything["caveat"]

    def test_part_depth_scales_the_torque_and_nothing_else(self, solved):
        deep = solve(DesignParams.from_dict(dict(DEMO, width_mm=12.0)))["comparison"]["fea"]
        base = solved["comparison"]["fea"]
        assert deep["peak_torque_nmm"] == pytest.approx(2 * base["peak_torque_nmm"], rel=1e-6)
        assert deep["path_offset_max_mm"] == pytest.approx(base["path_offset_max_mm"], rel=1e-6)

    def test_a_wide_swing_still_converges(self):
        """An absolute tolerance used to fail here at a residual of 2e-8."""
        result = solve(DesignParams.from_dict(dict(DEMO, swing_deg=80.0)))
        assert result["comparison"]["fea"]["peak_torque_nmm"] > 0.0

    def test_is_json_serialisable(self, solved):
        """It is going over the wire, so a NaN or a numpy scalar is a failure."""
        json.dumps(solved, allow_nan=False)

    def test_without_the_fea_the_margin_says_so_rather_than_guessing(self):
        result = solve(DesignParams.from_dict(dict(DEMO, solvers=["rigid"])))
        assert result["strain_margin"]["available"] is False


class TestFlexureMatrices:
    def test_theory_and_beam_solver_agree(self):
        joints = flexure_matrices(DesignParams.from_dict(DEMO))["joints"]
        assert set(joints) == {"A", "B", "C", "D"}
        for joint in joints.values():
            for point in joint["at"].values():
                assert point["largest_gap"] < 1e-8

    def test_turning_stiffness_at_the_middle_is_the_spring_of_the_simple_model(self, solved):
        """The two sections of the page describe the same flexure."""
        joints = flexure_matrices(DesignParams.from_dict(DEMO))["joints"]
        for name, joint in joints.items():
            spring = solved["feasibility"]["joints"][name]["stiffness_nmm_per_rad"]
            assert joint["at"]["middle"]["stiffness"][2][2] == pytest.approx(spring, rel=1e-3)


class TestBridge:
    def test_an_answer_is_remembered(self):
        payload = dict(DEMO, coupler_y_mm=38.25)
        first = ask("solve", payload)["result"]
        assert ask("solve", payload)["result"]["cache_key"] == first["cache_key"]
        assert first["cache_key"] in bridge._cache

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"ground_mm": None}, "Ground length is empty"),
            ({"ground_mm": "abc"}, "has to be a number"),
            ({"ground_mm": 400}, "cannot close"),
            ({"ground_mm": -3}, "more than 0"),
            ({"input_angle_deg": None}, "Input angle is empty"),
            ({"allowable_strain": 1.0}, "1% is 0.01"),
            ({"swing_deg": 0}, "more than 0"),
            ({"swing_deg": 300}, "cannot reach that whole swing"),
            (
                {
                    "ground_mm": 100,
                    "input_mm": 40,
                    "coupler_mm": 40,
                    "output_mm": 40,
                    "input_angle_deg": 170,
                },
                "cannot connect at this input angle",
            ),
        ],
    )
    def test_a_mistake_comes_back_as_a_sentence(self, change, expected):
        reply = ask("solve", dict(DEMO, **change))
        assert reply["ok"] is False
        assert expected in reply["error"]
        assert "NoneType" not in reply["error"]
        assert "np.float64" not in reply["error"]

    def test_unknown_names_do_not_raise(self):
        assert ask("nope")["ok"] is False
        assert "choose from" in ask("preset", {"name": "nope"})["error"]

    def test_the_csv_carries_the_caveat_and_every_state(self):
        lines = ask("csv", DEMO)["result"].splitlines()
        assert lines[0].startswith("# NOT A PHYSICAL PREDICTION")
        assert len(lines) == 2 + DEMO["n_steps"]
        assert all(len(line.split(",")) == len(lines[1].split(",")) for line in lines[2:])

    def test_a_saved_design_is_what_the_command_line_reads(self):
        linkage = Linkage.from_dict(ask("design", DEMO)["result"])
        assert linkage.input_range_deg == (79.0, 101.0)

    def test_the_drawn_path_is_the_solver_path(self):
        """The page draws solver output, never its own idea of where the point went."""
        from cmtool.api import simulate

        params = DesignParams.from_dict(DEMO)
        scene = ask("solve", DEMO)["result"]["scene"]
        rigid = simulate(
            params.to_linkage(), solver="rigid", input_angles_deg=scene["input_angles_deg"]
        )
        assert np.asarray(scene["models"]["rigid"]["path"]) == pytest.approx(rigid.path(), abs=1e-9)


class TestPage:
    def test_nothing_is_loaded_from_another_site(self):
        """Links to papers are fine. Scripts, styles, fonts and images are not."""
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        for tag in re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", page):
            assert "//" not in tag, tag
        for name in ("app.css", "worker.js", "backend.js"):
            text = (STATIC / name).read_text(encoding="utf-8")
            assert "http://" not in text and "https://" not in text, name

    def test_it_says_plainly_that_nothing_has_been_measured(self):
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        assert "No part has been printed or measured" in " ".join(page.split())

    def test_every_script_on_the_page_exists(self):
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        for source in re.findall(r'(?:src|href)="(static|shared)/([^"]+)"', page):
            folder = STATIC if source[0] == "static" else Path("src/cmtool/viz/static")
            assert (folder / source[1]).is_file(), source


@pytest.fixture(scope="module")
def client():
    """Return a test client, skipping rather than failing when the ui extra is absent."""
    testclient = pytest.importorskip("fastapi.testclient")
    from cmtool.ui.app import create_app

    with testclient.TestClient(create_app()) as test_client:
        yield test_client


class TestLocalServer:
    def test_serves_the_page_and_the_shared_drawing_module(self, client):
        assert client.get("/").text.startswith("<!DOCTYPE html>")
        assert "drawMechanism" in client.get("/shared/scene_draw.js").text
        assert client.get("/static/fonts/barlow-latin-400-normal.woff2").status_code == 200

    def test_meta_offers_the_examples_the_palette_and_cad(self, client):
        meta = client.post("/api/call/meta", json={}).json()["result"]
        assert [p["id"] for p in meta["presets"]] == list(PRESETS)
        assert "rigid" in meta["style"]["series"]
        assert isinstance(meta["cad_available"], bool)

    def test_solves_and_refuses_over_http(self, client):
        good = client.post("/api/call/solve", json=DEMO).json()
        assert good["result"]["scene"]["name"] == "test_design"
        bad = client.post("/api/call/solve", json=dict(DEMO, ground_mm=200.0)).json()
        assert "cannot close" in bad["error"]

    def test_an_unknown_export_is_a_404(self, client):
        assert client.post("/api/export/dxf", json=DEMO).status_code == 404

    def test_stl_and_print_sheet_build(self, client):
        pytest.importorskip("cadquery")
        stl = client.post("/api/export/stl", json=dict(DEMO, name="a/b"))
        assert stl.status_code == 200
        assert len(stl.content) > 10_000
        assert 'filename="a_b.stl"' in stl.headers["content-disposition"]
        sheet = client.post("/api/export/sheet", json=DEMO)
        assert "Print sheet" in sheet.text

    def test_finds_a_port_even_when_the_preferred_one_is_taken(self):
        """'Port 8765 is busy' is not a thing to discover in front of an audience."""
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen(1)
            busy = taken.getsockname()[1]
            chosen = find_port("127.0.0.1", busy)
        assert chosen != busy
        assert 1024 < chosen < 65536
