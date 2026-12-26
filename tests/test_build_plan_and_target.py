"""Batch 5 tests: BuildPlan, TargetProfile, profile/debug gating, resource ownership, and mock target."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from features import PRESETS, resolve_features
from features.photo.photo_lut.feature import PhotoLutFeature
from firmware.z52_c120.menu_catalog import MENU_TARGET_META
from firmware.z52_c120.png_catalog import PNG_ICON_GROUPS
from firmware.z52_c120.symbols import FW_FUNCS, FW_HOOKS
from z52patch.crypto import crc16_xmodem_fast
from z52patch import (
    Z52_C120_PROFILE,
    BuildContext,
    BuildPlan,
    CaveAllocator,
    Feature,
    HookSpec,
    Image,
    PageSpec,
    PatchBuilder,
    RamAllocator,
    make_mock_target_profile,
    plan_build,
)
from z52patch.menu_gen import TextSlotAllocator, generate_menu_tables_header
from z52patch.ui_schema import Text, ToggleWidget
from z52patch.png_gen import PngOverride, generate_png_overrides_header
from z52patch.manifest import (
    ValidatedLoaderManifest,
    verify_loader_manifest,
    verify_wl_patch_against_manifest,
)
from z52patch.slots import (
    LOADER_ABI_VERSION,
    LOADER_CAP_DEBUG_PROFILE,
    LOADER_HOOK_SLOTS,
    RESIDENT_LOADER_SOURCES,
    loader_capabilities_for_profile,
)

ROOT = Path(__file__).resolve().parents[1]
STOCK_MAIN_BI = ROOT / "local" / "unpacked_z52" / "eg2270_0120i0.bi"
LOADER_MANIFEST = ROOT / "build" / "loader" / "loader_manifest.json"


class _PortablePilotFeature(Feature):
    """Target-portable feature using only TargetProfile PNG, menu, and RAM paths."""

    name = "pilot_portable"
    domain = "display"
    description = "Portable pilot feature for mock TargetProfile verification"
    required_capabilities = ("png_service", "native_menu")
    optional_capabilities = (
        ("hdr_preview", "HDR preview disabled on target lacking DISP HDR capability"),
    )
    c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)
    tick_fn = "pilot_tick"
    ram_bytes = 512
    ram_align = 64

    def menu_items(self) -> list[PageSpec]:
        return [
            PageSpec(
                id="pilot_mode",
                title=Text("试点模式", "Pilot mode"),
                widget=ToggleWidget(
                    options=(Text("关", "OFF"), Text("开", "ON")),
                    short_options=(Text("关", "OFF"), Text("开", "ON")),
                    get_fn="pilot_menu_get",
                    pick_fn="pilot_menu_pick",
                ),
                after_stock_row=2,
                category="display",
                target="video",
            )
        ]

    def png_overrides(self) -> tuple[PngOverride, ...]:
        return (PngOverride(icon_group="pilot_badge", select_fn="pilot_select_png"),)


class _DebugRequiredCapFeature(Feature):
    name = "dbg_req_cap"
    domain = "core"
    description = "Debug-only feature requiring loader_debug_profile capability"
    debug_only = True
    required_capabilities = ("loader_debug_profile",)
    c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)
    tick_fn = "dbg_req_tick"
    ram_bytes = 128


class _DebugOptionalCapFeature(Feature):
    name = "dbg_opt_cap"
    domain = "core"
    description = "Debug-only feature degrading gracefully on release loader"
    debug_only = True
    optional_capabilities = (
        ("loader_debug_profile", "Debug loader telemetry unavailable on release Loader; basic mode active"),
    )
    c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)
    tick_fn = "dbg_opt_tick"
    ram_bytes = 128


class _HeavyRamFeature(Feature):
    name = "heavy_ram"
    domain = "display"
    description = "Feature requesting large RAM slice for budget exhaustion test"
    c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)
    ram_bytes = 4096
    ram_align = 64


class _ManyMenuFeature(Feature):
    name = "many_menus"
    domain = "display"
    description = "Feature requesting multiple menu items for text slot budget test"
    required_capabilities = ("native_menu",)
    c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)

    def menu_items(self) -> list[PageSpec]:
        return [
            PageSpec(
                id=f"many_item_{i}",
                title=Text(f"项目 {i}", f"Item {i}"),
                widget=ToggleWidget(
                    options=(Text("关", "OFF"), Text("开", "ON")),
                    short_options=(Text("关", "OFF"), Text("开", "ON")),
                    get_fn=f"many_get_{i}",
                    pick_fn=f"many_pick_{i}",
                ),
                after_stock_row=2,
                category="display",
                target="video",
            )
            for i in range(4)
        ]


def _make_fake_validated_manifest(profile: str) -> ValidatedLoaderManifest:
    caps = loader_capabilities_for_profile(profile)
    return ValidatedLoaderManifest(
        manifest_path=Path("/tmp/fake_loader_manifest.json"),
        schema_version=3,
        target="z52_c120",
        profile=profile,
        capabilities=caps,
        abi_version=LOADER_ABI_VERSION,
        api_size=192,
        loader_id=0x12345678,
        loader_hash="0" * 64,
        pre_backfill_sha256="0" * 64,
        pre_backfill_crc32=0x12345678,
        post_backfill_main_sha256=None,
        slot_count=len(LOADER_HOOK_SLOTS),
        slot_valid_mask=0,
        before_only_mask=0,
        load_va=0x40900000,
        code_max=0x280000,
        data_va=0x0A16580000,
        data_max=0x60000,
        state_ram_va=0x0A165F0000,
        loader_ram_va=0x0A165FF000,
        hook_slots=tuple(s.name for s in LOADER_HOOK_SLOTS),
        slots=LOADER_HOOK_SLOTS,
        symbols={},
        baseline_source="manifest_only",
        verified_loader_main=False,
    )


class TestBuildPlanDeterminismAndParity(unittest.TestCase):
    """§4.2: Shuffled/duplicated determinism, static-vs-dynamic parity, and generator non-reallocation."""

    @classmethod
    def setUpClass(cls) -> None:
        if STOCK_MAIN_BI.is_file():
            raw = STOCK_MAIN_BI.read_bytes()
            cls.stock_img = Image(raw[:-2] if len(raw) == Z52_C120_PROFILE.main_bytes + 2 else raw)
        else:
            cls.stock_img = None
        cls.validated_loader = (
            verify_loader_manifest(LOADER_MANIFEST, expected_profile="release")
            if LOADER_MANIFEST.is_file()
            else _make_fake_validated_manifest("release")
        )

    def test_plan_is_immutable(self) -> None:
        plan = plan_build(["log", "photo_lut"], mode="static", img=self.stock_img)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.profile = "debug"  # type: ignore[misc]

    def test_shuffled_and_duplicated_inputs_produce_identical_plans(self) -> None:
        canonical = list(PRESETS["full"])
        shuffled_dup = [
            "raw_precapture",
            "photo_lut",
            "log",
            "ui_zh",
            "photo_lut",
            "nraw_opengate",
            "false_color",
            "log_lut",
            "log",
            "shutter_sound",
            "photo_fx",
            "live_photo",
            "gate",
            "raw_precapture",
        ]
        for mode in ("static", "dynamic"):
            lm = self.validated_loader if mode == "dynamic" else None
            p1 = plan_build(canonical, mode=mode, img=self.stock_img, loader_manifest=lm)
            p2 = plan_build(shuffled_dup, mode=mode, img=self.stock_img, loader_manifest=lm)
            self.assertEqual(p1.features, p2.features)
            self.assertEqual(p1.sources, p2.sources)
            self.assertEqual(p1.ticks, p2.ticks)
            self.assertEqual(p1.init_fns, p2.init_fns)
            self.assertEqual(p1.hooks, p2.hooks)
            self.assertEqual(p1.png_overrides, p2.png_overrides)
            self.assertEqual(p1.menus, p2.menus)
            self.assertEqual(p1.ram_layout, p2.ram_layout)
            self.assertEqual(p1.text_slots, p2.text_slots)
            self.assertEqual(p1.degradations, p2.degradations)
            self.assertEqual(p1.dynamic_used_slots, p2.dynamic_used_slots)
            self.assertEqual(p1.dynamic_hook_regs, p2.dynamic_hook_regs)
            self.assertEqual(p1.to_manifest_dict(), p2.to_manifest_dict())

    def test_static_and_dynamic_plans_match_shared_declarations_and_explain_diffs(self) -> None:
        p_static = plan_build(PRESETS["full"], mode="static", img=self.stock_img)
        p_dyn = plan_build(
            PRESETS["full"],
            mode="dynamic",
            img=self.stock_img,
            loader_manifest=self.validated_loader,
        )

        # Shared declarations MUST match identically in content & order
        self.assertEqual(p_static.png_overrides, p_dyn.png_overrides)
        self.assertEqual(p_static.menus, p_dyn.menus)
        self.assertEqual(p_static.ticks, p_dyn.ticks)
        self.assertEqual(p_static.init_fns, p_dyn.init_fns)
        self.assertEqual(p_static.hooks, p_dyn.hooks)
        self.assertEqual(p_static.ram_layout, p_dyn.ram_layout)
        self.assertEqual(p_static.text_slots, p_dyn.text_slots)
        self.assertEqual(p_static.ram_primary_used_bytes, p_dyn.ram_primary_used_bytes)
        self.assertEqual(p_static.ram_ext_used_bytes, p_dyn.ram_ext_used_bytes)

        # Explicit explanation for static-only ui_zh in dynamic mode
        dyn_feat_by_name = {f.name: f for f in p_dyn.features}
        self.assertEqual(dyn_feat_by_name["ui_zh"].status, "static_only")
        self.assertIn("Static-only", dyn_feat_by_name["ui_zh"].reason)
        self.assertTrue(
            any(n.kind == "excluded" and n.feature == "ui_zh" for n in p_dyn.degradations)
        )

        # Gate MUST NOT be filtered wholesale: core files are resident_provided, z52_lv_pipe.c is linked!
        self.assertEqual(dyn_feat_by_name["gate"].status, "resident_provided")
        gate_srcs = {s.path.name: s for s in p_dyn.sources if s.owner == "gate"}
        self.assertEqual(gate_srcs["z52_gate.c"].status, "resident_provided")
        self.assertEqual(gate_srcs["z52_persist.c"].status, "resident_provided")
        self.assertEqual(gate_srcs["z52_fwver.c"].status, "resident_provided")
        self.assertEqual(gate_srcs["z52_lv_pipe.c"].status, "linked")
        self.assertIn("gate", p_dyn.ram_slots_dict)
        self.assertTrue(any(h.feature == "gate" for h in p_dyn.hooks))

        # Every resident source must be marked resident_provided, never linked into WL.PATCH
        res_set = {p.resolve() for p in RESIDENT_LOADER_SOURCES}
        for s in p_dyn.sources:
            if s.status == "linked":
                self.assertNotIn(s.path.resolve(), res_set)

        # N-RAW extra 6 FSFR text slots are pre-allocated in BuildPlan
        fsfr_slots = [ts for ts in p_dyn.text_slots if ts.owner == "nraw_fsfr_fx"]
        self.assertEqual(len(fsfr_slots), 1)
        self.assertEqual(fsfr_slots[0].feature, "nraw_opengate")
        self.assertEqual(fsfr_slots[0].count, 6)

    def test_generators_do_not_reallocate_when_consuming_build_plan(self) -> None:
        if self.stock_img is None:
            self.skipTest("stock eg2270_0120i0.bi required")
        plan = plan_build(PRESETS["full"], mode="static", img=self.stock_img)
        fresh_alloc = TextSlotAllocator.from_target(plan.target)
        cursor_before = fresh_alloc.cursor

        with tempfile.TemporaryDirectory() as td:
            gen_h = Path(td) / "z52_menu_gen.h"
            out_items = generate_menu_tables_header(
                self.stock_img,
                plan.menu_specs,
                gen_h,
                slot_allocator=fresh_alloc,
                target=plan.target,
                allocated_items=plan.allocated_menu_dicts,
            )
            # Allocator cursor MUST NOT advance when pre-allocated BuildPlan items are provided
            self.assertEqual(fresh_alloc.cursor, cursor_before)
            self.assertEqual(fresh_alloc.allocations, [])
            self.assertEqual(out_items, plan.allocated_menu_dicts)

            # NrawOpengateFeature.generate_headers MUST consume ctx.allocated_text_slots without re-allocating
            nraw_feat = next(f for f in plan.active_feature_instances if f.name == "nraw_opengate")
            pb = PatchBuilder(target=plan.target)
            ctx = BuildContext(
                builder=pb,
                gen_dir=Path(td),
                enabled_features=plan.enabled_feature_names,
                profile=plan.profile,
                target=plan.target,
                plan=plan,
                ram_slots=plan.ram_slots_dict,
                text_slots=fresh_alloc,
                allocated_text_slots=plan.text_slot_map,
            )
            nraw_feat.generate_headers(ctx)
            self.assertEqual(fresh_alloc.cursor, cursor_before)
            fsfr_h = (Path(td) / "z52_nraw_vft_fsfr_gen.h").read_text(encoding="utf-8")
            self.assertIn(f"#define Z52_SLOT_FSFR_32_BASE  {plan.text_slot_map['nraw_fsfr_fx'][0]}u", fsfr_h)

    def test_static_dry_run_manifest_ownership(self) -> None:
        if self.stock_img is None:
            self.skipTest("stock eg2270_0120i0.bi required")
        feats = resolve_features(["log", "false_color", "photo_lut"])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rep = PatchBuilder().build_features(feats, td_p / "a", "det_a", dry_run=True)
            self.assertEqual(rep["build_plan"]["mode"], "static")
            self.assertTrue(rep["ram_slots"])
            self.assertTrue(rep["menu_items"])
            self.assertTrue(rep["png_overrides"])
            self.assertTrue(rep["hook_chains"])
            for gname in ("z52_ram_slots.h", "z52_menu_gen.h", "z52_png_overrides_gen.h", "z52_hooks.c", "z52_dispatch.c"):
                self.assertTrue((td_p / "a" / "gen" / gname).is_file(), f"Missing generated {gname}")

    def test_eg_only_keyless_build_emits_eg_and_refuses_bin_repack(self) -> None:
        if not STOCK_MAIN_BI.is_file():
            self.skipTest("stock eg2270_0120i0.bi required")
        if shutil.which("clang") is None:
            self.skipTest("clang required")

        feats = resolve_features(["gate", "log"])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "eg_out"

            with (
                mock.patch(
                    "z52patch.builder.Z52Package",
                    side_effect=AssertionError("EG-only build accessed encrypted package"),
                ) as package_cls,
                mock.patch(
                    "z52patch.builder.verify_package_pair",
                    side_effect=AssertionError("EG-only build attempted package verification"),
                ) as verify_pair,
            ):
                pb = PatchBuilder(target=Z52_C120_PROFILE, eg_only=True)
                self.assertIsNone(pb.pkg)
                self.assertEqual(pb.eg_input_source, "unpacked_eg")
                self.assertEqual(pb.eg_input_path, STOCK_MAIN_BI)
                self.assertEqual(
                    pb.eg_input_sha256,
                    hashlib.sha256(STOCK_MAIN_BI.read_bytes()).hexdigest(),
                )
                self.assertEqual(pb.eg_payload_sha256, Z52_C120_PROFILE.main_sha256)

                rep = pb.build_features(feats, out_dir, "eg_test", eg_only=True)

                self.assertIs(rep["eg_only"], True)
                self.assertIs(rep["dry_run"], False)
                self.assertIsNone(rep["package_output"])
                self.assertIsNone(rep["package_sha256"])
                self.assertIs(rep["package_verified"], False)
                self.assertIsNone(rep["verification"])
                self.assertEqual(rep["input_source"], "unpacked_eg")

                eg_out = Path(rep["eg_output"])
                manifest_path = out_dir / "manifest.json"

                self.assertTrue(eg_out.is_file())
                self.assertTrue(manifest_path.is_file())
                self.assertEqual(
                    rep["generated_files"],
                    [str(eg_out), str(manifest_path)],
                )

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertIs(manifest["eg_only"], True)
                self.assertIs(manifest["dry_run"], False)
                self.assertIsNone(manifest["package_output"])
                self.assertIs(manifest["package_verified"], False)
                self.assertIsNone(manifest["verification"])
                self.assertEqual(manifest["input_source"], "unpacked_eg")
                self.assertEqual(manifest["input_sha256"], pb.eg_input_sha256)
                self.assertEqual(
                    manifest["input_payload_sha256"],
                    Z52_C120_PROFILE.main_sha256,
                )

                for pattern in ("*.bin", "*.DO_NOT_FLASH", "*.fxpatch"):
                    self.assertEqual(list(out_dir.rglob(pattern)), [])

                fail_dir = td_p / "fail_repack"
                with self.assertRaisesRegex(RuntimeError, r"--eg-only"):
                    pb.build_and_verify(
                        fail_dir,
                        "fail_repack",
                        eg_only=False,
                        dry_run=False,
                    )

                self.assertFalse(fail_dir.exists())
                package_cls.assert_not_called()
                verify_pair.assert_not_called()


class TestProfileAndDebugCapabilityGating(unittest.TestCase):
    """§4.2: release|debug isolation, debug_only rejection, and release-loader debug capability gating."""

    def test_release_rejects_debug_only_features_in_both_modes(self) -> None:
        rel_loader = _make_fake_validated_manifest("release")
        for mode in ("static", "dynamic"):
            with self.assertRaisesRegex(ValueError, "Release build rejects debug_only feature"):
                plan_build(
                    [_DebugOptionalCapFeature()],
                    mode=mode,
                    profile="release",
                    loader_manifest=rel_loader if mode == "dynamic" else None,
                )

    def test_release_rejects_debug_loader_manifest(self) -> None:
        dbg_loader = _make_fake_validated_manifest("debug")
        with self.assertRaisesRegex(ValueError, "Release build refuses non-release Loader manifest"):
            plan_build(
                ["false_color"],
                mode="dynamic",
                profile="release",
                loader_manifest=dbg_loader,
            )

    def test_debug_patch_on_release_loader_enforces_required_and_degrades_optional_capabilities(self) -> None:
        rel_loader = _make_fake_validated_manifest("release")
        dbg_loader = _make_fake_validated_manifest("debug")
        self.assertEqual(rel_loader.capabilities & LOADER_CAP_DEBUG_PROFILE, 0)
        self.assertNotEqual(dbg_loader.capabilities & LOADER_CAP_DEBUG_PROFILE, 0)

        # Required debug loader capability -> error on release loader, succeeds on debug loader
        with self.assertRaisesRegex(ValueError, r"dbg_req_cap.*loader_profile=release.*loader_debug_profile"):
            plan_build(
                [_DebugRequiredCapFeature()],
                mode="dynamic",
                profile="debug",
                loader_manifest=rel_loader,
            )
        ok_req = plan_build(
            [_DebugRequiredCapFeature()],
            mode="dynamic",
            profile="debug",
            loader_manifest=dbg_loader,
        )
        self.assertEqual(ok_req.features[0].status, "linked")
        self.assertEqual(ok_req.degradations, ())

        # Optional debug loader capability -> degrades cleanly on release loader and writes report
        deg_plan = plan_build(
            [_DebugOptionalCapFeature()],
            mode="dynamic",
            profile="debug",
            loader_manifest=rel_loader,
        )
        self.assertEqual(deg_plan.features[0].status, "degraded")
        self.assertEqual(deg_plan.features[0].degraded_capabilities, ("loader_debug_profile",))
        self.assertEqual(len(deg_plan.degradations), 1)
        self.assertEqual(deg_plan.degradations[0].kind, "degraded")
        self.assertEqual(deg_plan.degradations[0].capability, "loader_debug_profile")
        self.assertIn("basic mode", deg_plan.degradations[0].reason)
        rep = deg_plan.to_manifest_dict()
        self.assertEqual(len(rep["degradations"]), 1)  # type: ignore[arg-type]


class TestTargetProfileAndMockPortability(unittest.TestCase):
    """§4.3: Single-source TargetProfile, bare fallback removal, mock replacement & refusal."""

    def test_c120_profile_matches_single_source_and_photo_lut_has_no_bare_fallbacks(self) -> None:
        self.assertEqual(Z52_C120_PROFILE.id, "z52_c120")
        self.assertTrue(Z52_C120_PROFILE.flashable)
        self.assertEqual(dict(Z52_C120_PROFILE.fw_funcs), FW_FUNCS)
        self.assertEqual(dict(Z52_C120_PROFILE.fw_hooks), FW_HOOKS)
        self.assertEqual(set(Z52_C120_PROFILE.png_icon_groups.keys()), set(PNG_ICON_GROUPS.keys()))
        self.assertEqual(set(Z52_C120_PROFILE.menu_target_meta.keys()), set(MENU_TARGET_META.keys()))

        photo_lut_src = (ROOT / "features" / "photo" / "photo_lut" / "feature.py").read_text(encoding="utf-8")
        self.assertNotIn("getattr(FW_DATA", photo_lut_src)
        tree = ast.parse(photo_lut_src)
        bare_rom_literals = [
            hex(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and node.value >= 0x40000000
        ]
        self.assertEqual(bare_rom_literals, [], f"Found bare ROM/MMIO address literals in photo_lut/feature.py: {bare_rom_literals}")

    def test_mock_target_is_strictly_non_flashable(self) -> None:
        mock = make_mock_target_profile(Z52_C120_PROFILE, id="sim_z99")
        self.assertFalse(mock.flashable)
        with self.assertRaisesRegex(ValueError, "non-flashable"):
            mock.assert_flashable()

        if STOCK_MAIN_BI.is_file():
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "should_not_exist"
                pb = PatchBuilder(target=mock)
                with self.assertRaisesRegex(ValueError, "non-flashable"):
                    pb.build_features([_PortablePilotFeature()], out_dir=out_dir, name="sim_pkg", dry_run=False)
                self.assertFalse(out_dir.exists())
                with self.assertRaisesRegex(ValueError, "non-flashable"):
                    pb.build_and_verify(out_dir=out_dir, name="sim_pkg")
                self.assertFalse(out_dir.exists())

    def test_c120_only_features_do_not_silently_enable_on_other_targets(self) -> None:
        mock_other = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_other",
            capabilities=("png_service", "native_menu", "resource_alloc"),
        )
        for feat_name in ("ui_zh", "nraw_opengate", "raw_precapture", "photo_lut", "log"):
            with self.subTest(feature=feat_name):
                with self.assertRaisesRegex(ValueError, r"sim_other"):
                    plan_build([feat_name], mode="static", target=mock_other)

    def test_mock_target_replaces_png_and_menu_bindings_without_touching_feature_code(self) -> None:
        pilot = _PortablePilotFeature()
        mock_a = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_alpha",
            capabilities=("png_service", "native_menu", "hdr_preview"),
            fw_hooks={
                "mock_png_0": (0x4033626C, 0x40339094),
            },
            png_asset_hook_keys=("mock_png_0",),
            png_icon_groups={
                "pilot_badge": {"kind": "exact_pair", "solid_id": 4001, "outline_id": 4002},
            },
            budget_overrides={
                "text_slot_item_base": 200,
                "text_slot_max": 240,
                "menu_item_id_base": 20000,
            },
        )
        mock_b_meta = {k: dict(v) for k, v in Z52_C120_PROFILE.menu_target_meta.items()}
        mock_b_meta["video"] = {
            **mock_b_meta["video"],
            "stock_count": 20,
            "reuse_hidden_items": ((11, 0x7777),),
        }
        mock_b = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_beta",
            capabilities=("png_service", "native_menu"),  # lacks optional hdr_preview
            fw_hooks={
                "mock_png_alt": (0x40336404, 0x40339094),
            },
            png_asset_hook_keys=("mock_png_alt",),
            png_icon_groups={
                "pilot_badge": {"kind": "exact_pair", "solid_id": 5501, "outline_id": 5502},
            },
            menu_target_meta=mock_b_meta,
            budget_overrides={
                "text_slot_item_base": 210,
                "text_slot_max": 240,
                "menu_item_id_base": 30000,
            },
        )

        plan_a = plan_build([pilot], mode="static", target=mock_a)
        plan_b = plan_build([pilot], mode="static", target=mock_b)

        # PNG icon IDs & hook sites changed purely via TargetProfile
        self.assertEqual((plan_a.png_overrides[0].solid_id, plan_a.png_overrides[0].outline_id), (4001, 4002))
        self.assertEqual((plan_b.png_overrides[0].solid_id, plan_b.png_overrides[0].outline_id), (5501, 5502))
        self.assertEqual({h.spec.target_va for h in plan_a.hooks}, {0x4033626C})
        self.assertEqual({h.spec.target_va for h in plan_b.hooks}, {0x40336404})

        # Generated PNG header reflects replaced target icon IDs
        with tempfile.TemporaryDirectory() as td:
            ha = Path(td) / "a.h"
            hb = Path(td) / "b.h"
            generate_png_overrides_header(list(plan_a.png_overrides), ha)
            generate_png_overrides_header(list(plan_b.png_overrides), hb)
            self.assertIn("4001u, 4002u", ha.read_text(encoding="utf-8"))
            self.assertIn("5501u, 5502u", hb.read_text(encoding="utf-8"))

        # Menu IDs, text slots, and hidden-row reuse changed purely via TargetProfile
        self.assertEqual(plan_a.menus[0].label_slot, 200)
        self.assertEqual(plan_a.menus[0].parent_item_id, 20000)
        self.assertIsNone(plan_a.menus[0].reused_stock_row)

        self.assertEqual(plan_b.menus[0].label_slot, 210)
        self.assertEqual(plan_b.menus[0].parent_item_id, 0x7777)
        self.assertEqual(plan_b.menus[0].reused_stock_row, 11)
        self.assertEqual(plan_b.menus[0].opt_item_base, 30000)

        # Optional capability missing on sim_beta -> cleanly degraded with reason
        self.assertEqual(plan_a.features[0].status, "linked")
        self.assertEqual(plan_a.degradations, ())
        self.assertEqual(plan_b.features[0].status, "degraded")
        self.assertEqual(plan_b.features[0].degraded_capabilities, ("hdr_preview",))
        self.assertEqual(len(plan_b.degradations), 1)
        self.assertIn("HDR preview disabled", plan_b.degradations[0].reason)

    def test_missing_required_bindings_report_feature_and_target(self) -> None:
        pilot = _PortablePilotFeature()
        base_mock = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_missing",
            capabilities=("png_service", "native_menu"),
            png_icon_groups={"pilot_badge": {"kind": "exact_pair", "solid_id": 4001, "outline_id": 4002}},
        )

        # 1. Missing required PNG icon group
        m_no_group = make_mock_target_profile(base_mock, id="sim_no_group", png_icon_groups={})
        with self.assertRaisesRegex(ValueError, r"pilot_portable.*sim_no_group.*pilot_badge"):
            plan_build([pilot], mode="static", target=m_no_group)

        # 2. Missing required PNG hook binding
        m_no_hook = make_mock_target_profile(base_mock, id="sim_no_hook", drop_fw_hooks=("png_asset_get_0",))
        with self.assertRaisesRegex(ValueError, r"pilot_portable.*sim_no_hook.*png_asset_get_0"):
            plan_build([pilot], mode="static", target=m_no_hook)

        # 3. Missing required native menu target
        m_no_menu = make_mock_target_profile(base_mock, id="sim_no_menu", menu_valid_targets=("photo",))
        with self.assertRaisesRegex(ValueError, r"pilot_portable.*sim_no_menu.*video"):
            plan_build([pilot], mode="static", target=m_no_menu)

        # 4. Missing required target capability
        m_no_cap = make_mock_target_profile(base_mock, id="sim_no_cap", drop_capabilities=("png_service",))
        with self.assertRaisesRegex(ValueError, r"pilot_portable.*sim_no_cap.*png_service"):
            plan_build([pilot], mode="static", target=m_no_cap)

        # 5. Missing hook binding on real pilot feature (PhotoLutFeature) reports photo_lut + target
        m_no_mipu = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_no_mipu",
            drop_fw_hooks=("pc_lv_stage0",),
        )
        with self.assertRaisesRegex(ValueError, r"photo_lut.*sim_no_mipu.*pc_lv_stage0"):
            PhotoLutFeature().hooks(m_no_mipu)

    def test_shrinking_resource_budgets_fails_before_output_and_reports_shortfall(self) -> None:
        # 1. RAM budget shrunk (primary + ext both too small for 4096 B feature)
        m_small_ram = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_small_ram",
            budget_overrides={
                "feature_ram_limit_va": Z52_C120_PROFILE.budgets.primary_feature_ram_start_va + 1024,
                "ext_ram_limit_va": Z52_C120_PROFILE.budgets.ext_ram_va + 1024,
            },
        )
        with self.assertRaisesRegex(ValueError, r"heavy_ram.*available 1024B, shortfall 3072B"):
            plan_build([_HeavyRamFeature()], mode="static", target=m_small_ram)

        # Verify dry-run build fails before creating output directory!
        if STOCK_MAIN_BI.is_file():
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "out_ram"
                with self.assertRaisesRegex(ValueError, r"heavy_ram.*shortfall 3072B"):
                    PatchBuilder(target=m_small_ram).build_features(
                        [_HeavyRamFeature()], out_dir=out_dir, name="ram_fail", dry_run=True
                    )
                self.assertFalse(out_dir.exists())

        # 2. Text slot budget shrunk (4 items need 8 slots, give only 5 slots -> shortfall 1 on item 2)
        m_small_text = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_small_text",
            budget_overrides={
                "text_slot_item_base": 180,
                "text_slot_max": 184,  # 5 slots: item 0 (180..181), item 1 (182..183), item 2 needs 2 (avail 1, shortfall 1)
            },
        )
        with self.assertRaisesRegex(ValueError, r"many_menus:menu:many_item_2.*available 1, shortfall 1"):
            plan_build([_ManyMenuFeature()], mode="static", target=m_small_text)

        # 3. Loader tick budget shrunk
        m_small_ticks = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_small_ticks",
            budget_overrides={"loader_max_ticks": 1},
        )
        with self.assertRaisesRegex(ValueError, r"tick budget exhausted.*sim_small_ticks.*shortfall 1"):
            plan_build(
                [_DebugOptionalCapFeature(), _PortablePilotFeature()],
                mode="dynamic",
                profile="debug",
                target=make_mock_target_profile(
                    m_small_ticks,
                    id="sim_small_ticks",
                    png_icon_groups={"pilot_badge": {"kind": "exact_pair", "solid_id": 4001, "outline_id": 4002}},
                ),
            )

        # 4. Cave budget shrunk
        m_small_cave = make_mock_target_profile(
            Z52_C120_PROFILE,
            id="sim_small_cave",
            budget_overrides={"cave_code_limit": Z52_C120_PROFILE.budgets.cave_code_start + 1024},
        )
        cave = CaveAllocator.from_target(m_small_cave)
        with self.assertRaisesRegex(ValueError, r"pilot_blob.*available 1024B, shortfall 1024B"):
            cave.reserve(2048, "pilot_blob")

    def test_p1_text_slot_guards_static_only_ram_and_mock_id_parity(self) -> None:
        # 1. Mock target cannot reuse flashable target id
        with self.assertRaisesRegex(ValueError, "cannot reuse flashable target id"):
            make_mock_target_profile(Z52_C120_PROFILE, id="z52_c120")

        # 2. Duplicate text_slot_requests owner rejected by plan_build
        class _DupTextA(Feature):
            name = "dup_text_a"
            domain = "video"
            c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)

            def text_slot_requests(self) -> tuple[tuple[str, int], ...]:
                return (("shared_owner", 2),)

        class _DupTextB(Feature):
            name = "dup_text_b"
            domain = "video"
            c_sources = (ROOT / "runtime" / "drivers" / "z52_lv_pipe.c",)

            def text_slot_requests(self) -> tuple[tuple[str, int], ...]:
                return (("shared_owner", 3),)

        with self.assertRaisesRegex(ValueError, "Duplicate item text slot owner 'shared_owner'"):
            plan_build([_DupTextA(), _DupTextB()], mode="static", target=Z52_C120_PROFILE)

        # 3. Frozen BuildContext rejects undeclared text slot & count mismatch
        plan_ok = plan_build([_DupTextA()], mode="static", target=Z52_C120_PROFILE)
        seeded = TextSlotAllocator.from_target(Z52_C120_PROFILE)
        seeded.cursor = plan_ok.text_slot_item_next
        ctx = BuildContext(
            builder=None,  # type: ignore[arg-type]
            gen_dir=Path("/tmp"),
            enabled_features=plan_ok.enabled_feature_names,
            profile=plan_ok.profile,
            target=Z52_C120_PROFILE,
            plan=plan_ok,
            text_slots=seeded,
            allocated_text_slots=plan_ok.text_slot_map,
        )
        self.assertEqual(ctx.get_text_slot("shared_owner", 2), Z52_C120_PROFILE.budgets.text_slot_item_base)
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            ctx.get_text_slot("shared_owner", 6)
        with self.assertRaisesRegex(ValueError, "Undeclared text slot request"):
            ctx.get_text_slot("typo_owner", 2)
        # Seeded allocator cannot collide with pre-allocated slots
        self.assertGreaterEqual(ctx.text_slots.cursor, Z52_C120_PROFILE.budgets.text_slot_item_base + 2)

        # 4. Excluded static_only feature with ram_bytes > 0 must not reserve RAM in dynamic mode
        class _StaticOnlyRamFeature(Feature):
            name = "static_ram_only"
            domain = "core"
            static_only = True
            ram_bytes = 2048

        dyn_plan = plan_build(
            [_DupTextA(), _StaticOnlyRamFeature()],
            mode="dynamic",
            target=Z52_C120_PROFILE,
        )
        self.assertNotIn("static_ram_only", {r.owner for r in dyn_plan.ram_layout})

        # 5. PatchBuilder.build_features rejects profile mismatch against pre-built plan
        if STOCK_MAIN_BI.is_file():
            b = PatchBuilder(target=Z52_C120_PROFILE)
            dbg_plan = plan_build(["log"], mode="static", profile="debug", target=Z52_C120_PROFILE, img=b.img)
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(ValueError, "BuildPlan profile"):
                    b.build_features([], Path(td), "mismatch", dry_run=True, profile="release", plan=dbg_plan)

    def test_make_hook_all_four_kinds_and_validation(self) -> None:
        t = Z52_C120_PROFILE

        # 1. kind="bl" (2-tuple and explicit 3-tuple)
        h_bl = t.make_hook("lv_disp_submit", "my_bl_fn", stage="after", priority=25, purpose="bl test", feature="demo")
        self.assertEqual(h_bl.kind, "bl")
        self.assertTrue(h_bl.link)
        self.assertEqual((h_bl.target_va, h_bl.orig_callee), (0x402D5C28, t.fw_funcs["fw_disp_lv_submit"]))
        self.assertEqual((h_bl.fn, h_bl.stage, h_bl.priority, h_bl.purpose), ("my_bl_fn", "after", 25, "bl test"))
        self.assertIsNone(h_bl.skip_va)
        self.assertIsNone(h_bl.orig_insn)

        h_bl3 = t.make_hook("og_dims_0", "my_bl3_fn", feature="demo")
        self.assertEqual(h_bl3.kind, "bl")
        self.assertTrue(h_bl3.link)

        # 2. kind="b_call" (3-tuple)
        h_bcall = t.make_hook("lv_disp_task_submit", "my_bcall_fn", stage="before", priority=60, feature="demo")
        self.assertEqual(h_bcall.kind, "b_call")
        self.assertFalse(h_bcall.link)
        self.assertEqual((h_bcall.target_va, h_bcall.orig_callee), (0x402BF514, t.fw_funcs["fw_disp_lv_task_submit"]))

        # 3. kind="b_tail_regs" (3-tuple, before-only)
        h_tail = t.make_hook("lv_mask_0", "my_tail_fn", stage="before", feature="demo")
        self.assertEqual(h_tail.kind, "b_tail_regs")
        self.assertFalse(h_tail.link)
        with self.assertRaisesRegex(ValueError, "only supports stage='before'"):
            t.make_hook("lv_mask_0", "my_tail_fn", stage="after", feature="demo")

        # 4. kind="b_cond_skip" (5-tuple, before-only)
        h_skip = t.make_hook("tdec_e_rel", "my_skip_fn", stage="before", feature="demo")
        self.assertEqual(h_skip.kind, "b_cond_skip")
        self.assertFalse(h_skip.link)
        self.assertEqual(h_skip.target_va, 0x40E765DC)
        self.assertEqual(h_skip.orig_callee, 0x40E765DC + 4)
        self.assertEqual(h_skip.skip_va, t.fw_funcs["fw_tdec_e_rel_skip"])
        self.assertEqual(h_skip.orig_insn, 0xF94362E0)
        with self.assertRaisesRegex(ValueError, "only supports stage='before'"):
            t.make_hook("tdec_e_rel", "my_skip_fn", stage="after", feature="demo")

        # 5. Error validation: missing key & malformed FW_HOOKS entries
        with self.assertRaisesRegex(ValueError, "missing firmware hook binding 'no_such_hook'"):
            t.make_hook("no_such_hook", "my_fn", feature="demo")

        bad_mock = make_mock_target_profile(
            t,
            id="sim_bad_hooks",
            fw_hooks={
                "bad_len": (0x40000000, 0x40000004, "bl", 0),
                "bad_cond3": (0x40000000, 0x40000004, "b_cond_skip"),
                "bad_kind5": (0x40000000, 0x40000004, "bl", 0x40000008, 0xD503201F),
            },
        )
        with self.assertRaisesRegex(ValueError, "unsupported tuple length 4"):
            bad_mock.make_hook("bad_len", "my_fn", feature="demo")
        with self.assertRaisesRegex(ValueError, "requires a 5-tuple"):
            bad_mock.make_hook("bad_cond3", "my_fn", feature="demo")
        with self.assertRaisesRegex(ValueError, "only supported for kind='b_cond_skip'"):
            bad_mock.make_hook("bad_kind5", "my_fn", feature="demo")


class TestBuildPlanCliDynamicDeterminism(unittest.TestCase):
    """End-to-end CLI check: shuffled --features produces byte-identical Pure-RO WL.PATCH + ownership report."""

    @unittest.skipUnless(LOADER_MANIFEST.is_file() and STOCK_MAIN_BI.is_file(), "Loader manifest & stock MAIN required")
    def test_cli_build_patch_shuffled_determinism_and_manifest_plan(self) -> None:
        validated = verify_loader_manifest(LOADER_MANIFEST, expected_profile="release")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out1 = td_p / "sd1"
            out2 = td_p / "sd2"
            for out_dir, feats_arg in (
                (out1, "log,false_color,photo_lut"),
                (out2, "photo_lut,false_color,log,photo_lut,gate"),
            ):
                res = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "patch.py"),
                        "--build-patch",
                        "--loader-manifest",
                        str(LOADER_MANIFEST),
                        "--features",
                        feats_arg,
                        "--out-dir",
                        str(out_dir),
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"patch.py failed:\n{res.stdout}\n{res.stderr}")

            p1 = (out1 / "Z52" / "WL.PATCH").read_bytes()
            p2 = (out2 / "Z52" / "WL.PATCH").read_bytes()
            self.assertEqual(p1, p2, "Shuffled/duplicated CLI --features produced different WL.PATCH bytes")

            hdr = verify_wl_patch_against_manifest(p1, validated)
            self.assertEqual(hdr.data_size, 0)
            self.assertEqual(hdr.bss_size, 0)

            m1 = json.loads((out1 / "patch_manifest.json").read_text(encoding="utf-8"))
            m2 = json.loads((out2 / "patch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m1["build_plan"], m2["build_plan"])
            bp = m1["build_plan"]
            self.assertEqual(bp["mode"], "dynamic")
            self.assertEqual(bp["profile"], "release")
            self.assertEqual(bp["target"]["id"], "z52_c120")
            self.assertTrue(any(r["owner"] == "png_service" for r in bp["ram_layout"]))
            self.assertTrue(any(s["owner"] == "gate" and s["status"] == "linked" for s in bp["sources"]))
            self.assertTrue(any(s["owner"] == "gate" and s["status"] == "resident_provided" for s in bp["sources"]))


class TestEgOnlyMode(unittest.TestCase):
    """EG-only input selection, validation, manifest, CLI, and isolation regressions."""

    REPO_ROOT = Path(__file__).resolve().parents[1]
    PATCH_SCRIPT = REPO_ROOT / "patch.py"

    @staticmethod
    def _sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _with_crc(payload: bytes) -> bytes:
        return payload + struct.pack(">H", crc16_xmodem_fast(payload))

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

        self.payload = bytes(range(64))

        # Retain the known flashable target's configuration and allocators.
        # Only the stock MAIN identity and synthetic input filenames change.
        self.target = replace(
            Z52_C120_PROFILE,
            stock_filename="synthetic_stock.bin",
            stock_eg_filename="synthetic_main.bi",
            main_bytes=len(self.payload),
            main_sha256=self._sha(self.payload),
        )

        self.stock_path = (
            self.root / "local" / "origin_bin" / self.target.stock_filename
        )
        self.aes_path = (
            self.root / "local" / "keys_backup" / "z52_aes_48b.bin"
        )
        self.salt_path = (
            self.root / "local" / "keys_backup" / "z52_sha1_salt_8b.bin"
        )
        self.unpacked_path = (
            self.root / "local" / "unpacked_z52" / self.target.stock_eg_filename
        )

        self.stock_raw = b"synthetic encrypted stock package"
        self.aes_raw = bytes(range(48))
        self.salt_raw = bytes(range(8))

        root_patch = mock.patch("z52patch.builder.ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _write_encrypted_inputs(self) -> None:
        self._write(self.stock_path, self.stock_raw)
        self._write(self.aes_path, self.aes_raw)
        self._write(self.salt_path, self.salt_raw)

    def _write_unpacked(self, raw: bytes | None = None) -> None:
        self._write(
            self.unpacked_path,
            self.payload if raw is None else raw,
        )

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-B", str(self.PATCH_SCRIPT), *args],
            cwd=self.REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    def _assert_no_package_artifacts(self, out_dir: Path) -> None:
        for pattern in ("*.bin", "*.DO_NOT_FLASH", "*.fxpatch"):
            self.assertEqual(
                list(out_dir.rglob(pattern)),
                [],
                f"Unexpected package artifact matching {pattern}",
            )

    def test_cli_rejects_incompatible_modes_before_firmware_access(self) -> None:
        cases = (
            ("--eg-only", "--emit-fxpatch"),
            ("--eg-only", "--dry-run"),
            ("--eg-only", "--build-patch"),
            ("--eg-only", "--allow-flash"),
            ("--build-loader", "--eg-only", "--dry-run"),
            ("--build-loader", "--eg-only", "--allow-flash"),
            ("--build-loader", "--eg-only", "--emit-fxpatch"),
            ("--emit-fxpatch", "--build-patch"),
            ("--emit-fxpatch", "--dry-run"),
        )

        for argv in cases:
            with self.subTest(argv=argv):
                proc = self._run_cli(*argv)
                output = proc.stdout + proc.stderr

                self.assertNotEqual(proc.returncode, 0, output)
                self.assertIn("ERROR:", output)
                self.assertNotIn("Traceback", output)
                self.assertNotIn("FileNotFoundError", output)

                for flag in argv:
                    if flag != "--build-loader":
                        self.assertIn(flag, output)

    def test_default_builder_missing_inputs_never_use_unpacked_eg(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        cases = (
            (self.stock_path, self.stock_raw),
            (self.aes_path, self.aes_raw),
            (self.salt_path, self.salt_raw),
        )

        with mock.patch("z52patch.builder.Z52Package") as package_cls:
            for missing_path, original_data in cases:
                with self.subTest(missing_path=missing_path):
                    missing_path.unlink()
                    try:
                        with self.assertRaises(FileNotFoundError) as exc:
                            PatchBuilder(target=self.target, eg_only=False)

                        self.assertEqual(
                            Path(exc.exception.filename),
                            missing_path,
                        )
                    finally:
                        self._write(missing_path, original_data)

            package_cls.assert_not_called()

    def test_default_builder_explicit_missing_stock_never_falls_back(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()
        missing_stock = self.root / "missing_stock.bin"

        with (
            mock.patch("z52patch.builder.Z52Package") as package_cls,
            self.assertRaises(FileNotFoundError) as exc,
        ):
            PatchBuilder(
                stock_path=missing_stock,
                target=self.target,
            )

        self.assertEqual(Path(exc.exception.filename), missing_stock)
        package_cls.assert_not_called()

    def test_default_builder_requires_eg_only_for_unpacked_path(self) -> None:
        self._write_unpacked()

        with self.assertRaisesRegex(ValueError, r"eg_only=True"):
            PatchBuilder(
                target=self.target,
                eg_only=False,
                unpacked_eg_path=self.unpacked_path,
            )

    def test_eg_only_rejects_mixed_explicit_input_sources(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        cases = (
            {"stock_path": self.stock_path},
            {"aes_path": self.aes_path},
            {"salt_path": self.salt_path},
            {
                "stock_path": self.stock_path,
                "aes_path": self.aes_path,
                "salt_path": self.salt_path,
            },
        )

        for explicit_inputs in cases:
            with self.subTest(explicit_inputs=explicit_inputs):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    PatchBuilder(
                        target=self.target,
                        eg_only=True,
                        unpacked_eg_path=self.unpacked_path,
                        **explicit_inputs,
                    )

    def test_eg_only_missing_explicit_encrypted_inputs_never_fall_back(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        cases = (
            ("stock_path", self.root / "missing_stock.bin"),
            ("aes_path", self.root / "missing_aes.bin"),
            ("salt_path", self.root / "missing_salt.bin"),
        )

        with mock.patch("z52patch.builder.Z52Package") as package_cls:
            for keyword, missing_path in cases:
                with self.subTest(keyword=keyword):
                    with self.assertRaises(FileNotFoundError) as exc:
                        PatchBuilder(
                            target=self.target,
                            eg_only=True,
                            **{keyword: missing_path},
                        )

                    self.assertEqual(
                        Path(exc.exception.filename),
                        missing_path,
                    )

            package_cls.assert_not_called()

    def test_eg_only_missing_explicit_unpacked_path_never_falls_back(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()
        missing_path = self.root / "missing_explicit.bi"

        with mock.patch("z52patch.builder.Z52Package") as package_cls:
            with self.assertRaises(FileNotFoundError) as exc:
                PatchBuilder(
                    target=self.target,
                    eg_only=True,
                    unpacked_eg_path=missing_path,
                )

            self.assertIn(str(missing_path), str(exc.exception))
            package_cls.assert_not_called()

    def test_eg_only_missing_all_inputs_reports_both_sources(self) -> None:
        with self.assertRaises(FileNotFoundError) as exc:
            PatchBuilder(target=self.target, eg_only=True)

        message = str(exc.exception)
        for path in (
            self.unpacked_path,
            self.stock_path,
            self.aes_path,
            self.salt_path,
        ):
            self.assertIn(str(path), message)

    def test_unpacked_exact_main_size_is_accepted(self) -> None:
        self._write_unpacked()

        with mock.patch("z52patch.builder.Z52Package") as package_cls:
            pb = PatchBuilder(
                target=self.target,
                eg_only=True,
                unpacked_eg_path=self.unpacked_path,
            )

        package_cls.assert_not_called()
        self.assertTrue(pb.eg_only)
        self.assertIsNone(pb.pkg)
        self.assertEqual(pb.stock_raw, b"")
        self.assertEqual(pb.aes_48b, b"")
        self.assertEqual(pb.salt_8b, b"")
        self.assertEqual(pb.img.original, self.payload)
        self.assertEqual(pb.eg_input_source, "unpacked_eg")
        self.assertEqual(pb.eg_input_path, self.unpacked_path)
        self.assertEqual(pb.eg_input_sha256, self._sha(self.payload))
        self.assertEqual(pb.eg_payload_sha256, self._sha(self.payload))

    def test_unpacked_valid_big_endian_crc16_is_accepted(self) -> None:
        raw = self._with_crc(self.payload)
        self._write_unpacked(raw)

        pb = PatchBuilder(
            target=self.target,
            eg_only=True,
            unpacked_eg_path=self.unpacked_path,
        )

        self.assertIsNone(pb.pkg)
        self.assertEqual(pb.img.original, self.payload)
        self.assertEqual(pb.eg_input_source, "unpacked_eg")
        self.assertEqual(pb.eg_input_path, self.unpacked_path)
        self.assertEqual(pb.eg_input_sha256, self._sha(raw))
        self.assertEqual(pb.eg_payload_sha256, self._sha(self.payload))
        self.assertNotEqual(pb.eg_input_sha256, pb.eg_payload_sha256)

    def test_unpacked_corrupted_crc16_is_rejected(self) -> None:
        raw = bytearray(self._with_crc(self.payload))
        raw[-1] ^= 0x01
        self._write_unpacked(bytes(raw))

        with self.assertRaisesRegex(ValueError, "CRC16"):
            PatchBuilder(
                target=self.target,
                eg_only=True,
                unpacked_eg_path=self.unpacked_path,
            )

    def test_unpacked_wrong_sizes_are_rejected(self) -> None:
        cases = (
            self.payload[:-1],
            self.payload + b"\x00",
            self.payload + b"\x00\x00\x00\x00",
        )

        for raw in cases:
            with self.subTest(size=len(raw)):
                self._write_unpacked(raw)

                with self.assertRaisesRegex(ValueError, "size"):
                    PatchBuilder(
                        target=self.target,
                        eg_only=True,
                        unpacked_eg_path=self.unpacked_path,
                    )

    def test_unpacked_wrong_main_sha256_is_rejected(self) -> None:
        wrong_payload = bytes([self.payload[0] ^ 0x01]) + self.payload[1:]

        for raw in (wrong_payload, self._with_crc(wrong_payload)):
            with self.subTest(size=len(raw)):
                self._write_unpacked(raw)

                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    PatchBuilder(
                        target=self.target,
                        eg_only=True,
                        unpacked_eg_path=self.unpacked_path,
                    )

    def test_invalid_default_unpacked_eg_never_falls_back_to_keys(self) -> None:
        self._write_encrypted_inputs()
        raw = bytearray(self._with_crc(self.payload))
        raw[-1] ^= 0x01
        self._write_unpacked(bytes(raw))

        with mock.patch("z52patch.builder.Z52Package") as package_cls:
            with self.assertRaisesRegex(ValueError, "CRC16"):
                PatchBuilder(target=self.target, eg_only=True)

            package_cls.assert_not_called()

    def test_build_features_signature_preserves_keyword_only_compatibility(self) -> None:
        sig = inspect.signature(PatchBuilder.build_features)
        parameters = sig.parameters

        self.assertEqual(
            list(parameters),
            [
                "self",
                "features",
                "out_dir",
                "name",
                "new_eg_name",
                "do_not_flash_suffix",
                "dry_run",
                "profile",
                "plan",
                "eg_only",
            ],
        )
        self.assertEqual(
            parameters["eg_only"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertIs(parameters["eg_only"].default, False)
        self.assertEqual(list(parameters)[-2:], ["plan", "eg_only"])

        for parameter in (
            "new_eg_name",
            "do_not_flash_suffix",
            "dry_run",
            "profile",
            "plan",
            "eg_only",
        ):
            self.assertEqual(
                parameters[parameter].kind,
                inspect.Parameter.KEYWORD_ONLY,
            )

        verify_sig = inspect.signature(PatchBuilder.build_and_verify)
        self.assertEqual(
            verify_sig.parameters["eg_only"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertIs(verify_sig.parameters["eg_only"].default, False)

    def test_build_methods_reject_dry_run_with_eg_only(self) -> None:
        self._write_unpacked()
        pb = PatchBuilder(target=self.target, eg_only=True)
        out_dir = self.root / "invalid_modes"

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            pb.build_features(
                [],
                out_dir,
                "invalid",
                dry_run=True,
                eg_only=True,
            )

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            pb.build_and_verify(
                out_dir,
                "invalid",
                dry_run=True,
                eg_only=True,
            )

        self.assertFalse(out_dir.exists())

    def test_eg_only_prefers_unpacked_without_accessing_stock_or_keys(self) -> None:
        raw = self._with_crc(self.payload)
        self._write_unpacked(raw)
        self._write_encrypted_inputs()

        forbidden_paths = {
            self.stock_path,
            self.aes_path,
            self.salt_path,
        }

        original_is_file = Path.is_file
        original_read_bytes = Path.read_bytes

        def guarded_is_file(path: Path) -> bool:
            if path in forbidden_paths:
                raise AssertionError(f"Unexpected encrypted input probe: {path}")
            return original_is_file(path)

        def guarded_read_bytes(path: Path) -> bytes:
            if path in forbidden_paths:
                raise AssertionError(f"Unexpected encrypted input read: {path}")
            return original_read_bytes(path)

        with (
            mock.patch.object(Path, "is_file", guarded_is_file),
            mock.patch.object(Path, "read_bytes", guarded_read_bytes),
            mock.patch(
                "z52patch.builder.Z52Package",
                side_effect=AssertionError("Unexpected encrypted package construction"),
            ) as package_cls,
        ):
            pb = PatchBuilder(target=self.target, eg_only=True)

        package_cls.assert_not_called()
        self.assertIsNone(pb.pkg)
        self.assertEqual(pb.stock_raw, b"")
        self.assertEqual(pb.aes_48b, b"")
        self.assertEqual(pb.salt_8b, b"")
        self.assertEqual(pb.img.original, self.payload)
        self.assertEqual(pb.eg_input_source, "unpacked_eg")
        self.assertEqual(pb.eg_input_sha256, self._sha(raw))
        self.assertEqual(pb.eg_payload_sha256, self._sha(self.payload))

    def test_eg_only_build_manifest_and_repack_guard(self) -> None:
        raw = self._with_crc(self.payload)
        self._write_unpacked(raw)

        out_dir = self.root / "eg_output"
        eg_prefix = self.target.eg_prefix or "eg2270"
        eg_out = out_dir / f"{eg_prefix}_synthetic.bi"
        manifest_path = out_dir / "manifest.json"

        with (
            mock.patch(
                "z52patch.builder.Z52Package",
                side_effect=AssertionError("Unexpected encrypted package construction"),
            ) as package_cls,
            mock.patch(
                "z52patch.builder.verify_package_pair",
                side_effect=AssertionError("Unexpected package verification"),
            ) as verify_pair,
        ):
            pb = PatchBuilder(target=self.target, eg_only=True)

            result = pb.build_and_verify(
                out_dir,
                "synthetic",
                eg_only=True,
                dry_run=False,
            )

            self.assertTrue(eg_out.is_file())
            self.assertTrue(manifest_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            for report in (result, manifest):
                with self.subTest(report="memory" if report is result else "disk"):
                    self.assertIs(report["eg_only"], True)
                    self.assertIs(report["dry_run"], False)
                    self.assertIsNone(report["package_output"])
                    self.assertIsNone(report["package_sha256"])
                    self.assertIs(report["package_verified"], False)
                    self.assertIsNone(report["verification"])

                    self.assertEqual(report["input_source"], "unpacked_eg")
                    self.assertEqual(report["input_path"], str(self.unpacked_path))
                    self.assertEqual(report["input_sha256"], self._sha(raw))
                    self.assertEqual(
                        report["input_payload_sha256"],
                        self._sha(self.payload),
                    )
                    self.assertEqual(report["eg_output"], str(eg_out))
                    self.assertEqual(
                        report["eg_sha256"],
                        self._sha(eg_out.read_bytes()),
                    )
                    self.assertEqual(
                        report["generated_files"],
                        [str(eg_out), str(manifest_path)],
                    )

            self.assertEqual(
                {path.name for path in out_dir.iterdir()},
                {eg_out.name, "manifest.json"},
            )
            self._assert_no_package_artifacts(out_dir)

            fail_dir = self.root / "forbidden_repack"
            with self.assertRaisesRegex(RuntimeError, r"--eg-only"):
                pb.build_and_verify(
                    fail_dir,
                    "forbidden",
                    eg_only=False,
                    dry_run=False,
                )

            self.assertFalse(fail_dir.exists())
            package_cls.assert_not_called()
            verify_pair.assert_not_called()

    def test_eg_only_preserves_preexisting_files_and_excludes_them_from_manifest(self) -> None:
        self._write_unpacked()
        out_dir = self.root / "existing_output"

        existing = {
            out_dir / "old.bin": b"existing package",
            out_dir / "old.bin.DO_NOT_FLASH": b"existing protected package",
            out_dir / "old.fxpatch": b"existing differential patch",
        }

        for path, data in existing.items():
            self._write(path, data)

        pb = PatchBuilder(target=self.target, eg_only=True)
        report = pb.build_and_verify(
            out_dir,
            "isolated",
            eg_only=True,
        )

        manifest_path = out_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_files = [report["eg_output"], str(manifest_path)]

        self.assertEqual(report["generated_files"], expected_files)
        self.assertEqual(manifest["generated_files"], expected_files)

        for path, data in existing.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertNotIn(str(path), manifest["generated_files"])

    def test_eg_only_encrypted_fallback_extracts_without_repacking(self) -> None:
        self._write_encrypted_inputs()
        self.assertFalse(self.unpacked_path.exists())

        out_dir = self.root / "encrypted_fallback"

        with (
            mock.patch("z52patch.builder.Z52Package") as package_cls,
            mock.patch("z52patch.builder.verify_package_pair") as verify_pair,
        ):
            package = package_cls.return_value
            package.eg_payload = self.payload

            pb = PatchBuilder(target=self.target, eg_only=True)

            package_cls.assert_called_once_with(
                self.stock_raw,
                self.aes_raw,
                self.salt_raw,
            )
            self.assertIsNone(pb.pkg)
            self.assertEqual(pb.img.original, self.payload)
            self.assertEqual(pb.eg_input_source, "encrypted_package")
            self.assertEqual(pb.eg_input_path, self.stock_path)
            self.assertEqual(pb.eg_input_sha256, self._sha(self.stock_raw))
            self.assertEqual(pb.eg_payload_sha256, self._sha(self.payload))

            report = pb.build_and_verify(
                out_dir,
                "fallback",
                eg_only=True,
                dry_run=False,
            )

            manifest = json.loads(
                (out_dir / "manifest.json").read_text(encoding="utf-8")
            )

            for result in (report, manifest):
                self.assertIs(result["eg_only"], True)
                self.assertIs(result["dry_run"], False)
                self.assertEqual(result["input_source"], "encrypted_package")
                self.assertEqual(result["input_path"], str(self.stock_path))
                self.assertEqual(result["input_sha256"], self._sha(self.stock_raw))
                self.assertEqual(
                    result["input_payload_sha256"],
                    self._sha(self.payload),
                )
                self.assertIsNone(result["package_output"])
                self.assertIsNone(result["package_sha256"])
                self.assertIs(result["package_verified"], False)
                self.assertIsNone(result["verification"])
                self.assertEqual(
                    result["generated_files"],
                    [
                        result["eg_output"],
                        str(out_dir / "manifest.json"),
                    ],
                )

            self.assertTrue(Path(report["eg_output"]).is_file())
            self._assert_no_package_artifacts(out_dir)

            with self.assertRaisesRegex(RuntimeError, r"--eg-only"):
                pb.build_and_verify(
                    self.root / "forbidden_encrypted_repack",
                    "forbidden",
                    eg_only=False,
                    dry_run=False,
                )

            package.replace_main.assert_not_called()
            verify_pair.assert_not_called()

    def test_explicit_encrypted_inputs_override_available_unpacked_eg(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        for keyword, path in (
            ("stock_path", self.stock_path),
            ("aes_path", self.aes_path),
            ("salt_path", self.salt_path),
        ):
            with self.subTest(keyword=keyword):
                with mock.patch("z52patch.builder.Z52Package") as package_cls:
                    package_cls.return_value.eg_payload = self.payload

                    pb = PatchBuilder(
                        target=self.target,
                        eg_only=True,
                        **{keyword: path},
                    )

                    package_cls.assert_called_once_with(
                        self.stock_raw,
                        self.aes_raw,
                        self.salt_raw,
                    )
                    self.assertIsNone(pb.pkg)
                    self.assertEqual(pb.img.original, self.payload)
                    self.assertEqual(pb.eg_input_source, "encrypted_package")
                    self.assertEqual(pb.eg_input_path, self.stock_path)
                    self.assertEqual(pb.eg_input_sha256, self._sha(self.stock_raw))

    def test_normal_builder_preserves_encrypted_repack_and_verification(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        out_dir = self.root / "normal_release"
        patched_raw = b"synthetic repacked firmware"
        verification = {"status": "VERIFIED"}

        with (
            mock.patch("z52patch.builder.Z52Package") as package_cls,
            mock.patch(
                "z52patch.builder.verify_package_pair",
                return_value=verification,
            ) as verify_pair,
        ):
            package = package_cls.return_value
            package.eg_payload = self.payload
            package.replace_main.return_value = patched_raw

            pb = PatchBuilder(target=self.target)

            package_cls.assert_called_once_with(
                self.stock_raw,
                self.aes_raw,
                self.salt_raw,
            )
            self.assertIs(pb.pkg, package)
            self.assertFalse(pb.eg_only)
            self.assertEqual(pb.eg_input_source, "encrypted_package")

            report = pb.build_and_verify(out_dir, "release")

            package.replace_main.assert_called_once_with(
                Path(report["eg_output"]).read_bytes(),
                new_eg_name=None,
            )
            verify_pair.assert_called_once_with(
                self.stock_raw,
                patched_raw,
                self.aes_raw,
                self.salt_raw,
                allowed_main_ranges=[],
                expected_eg_name=None,
            )

            pkg_out = out_dir / "synthetic_stock_release.bin.DO_NOT_FLASH"
            self.assertEqual(pkg_out.read_bytes(), patched_raw)

            self.assertIs(report["eg_only"], False)
            self.assertIs(report["dry_run"], False)
            self.assertIs(report["package_verified"], True)
            self.assertEqual(report["verification"], verification)
            self.assertEqual(report["package_output"], str(pkg_out))
            self.assertEqual(report["package_sha256"], self._sha(patched_raw))
            self.assertEqual(
                report["generated_files"],
                [
                    report["eg_output"],
                    str(out_dir / "manifest.json"),
                    str(pkg_out),
                ],
            )

    def test_normal_loader_dry_run_skips_repack_and_keeps_distinct_mode(self) -> None:
        self._write_unpacked()
        self._write_encrypted_inputs()

        with (
            mock.patch("z52patch.builder.Z52Package") as package_cls,
            mock.patch("z52patch.builder.verify_package_pair") as verify_pair,
        ):
            package = package_cls.return_value
            package.eg_payload = self.payload

            pb = PatchBuilder(target=self.target)
            out_dir = self.root / "normal_dry_run"

            report = pb.build_and_verify(
                out_dir,
                "loader",
                dry_run=True,
                eg_only=False,
            )

            self.assertIs(report["dry_run"], True)
            self.assertIs(report["eg_only"], False)
            self.assertEqual(report["input_source"], "encrypted_package")
            self.assertIsNone(report["package_output"])
            self.assertIsNone(report["package_sha256"])
            self.assertIs(report["package_verified"], False)
            self.assertIsNone(report["verification"])
            self.assertTrue(Path(report["eg_output"]).is_file())

            package.replace_main.assert_not_called()
            verify_pair.assert_not_called()
            self._assert_no_package_artifacts(out_dir)

    def test_default_eg_only_loader_dirs_isolated_from_release_dirs(self) -> None:
        import patch as patch_cli

        self.assertNotEqual(patch_cli.DEFAULT_LOADER_EG_ONLY_DIR, patch_cli.DEFAULT_LOADER_DIR)
        self.assertNotEqual(patch_cli.DEFAULT_LOADER_DEBUG_EG_ONLY_DIR, patch_cli.DEFAULT_LOADER_DEBUG_DIR)

    def test_cli_release_loader_eg_only_is_deterministic(self) -> None:
        if not STOCK_MAIN_BI.is_file():
            self.skipTest("stock eg2270_0120i0.bi required")
        if shutil.which("clang") is None:
            self.skipTest("clang required")

        stock_raw = STOCK_MAIN_BI.read_bytes()
        expected_input_sha = self._sha(stock_raw)

        builds = []

        for run_number in (1, 2):
            out_dir = self.root / f"loader_run_{run_number}"

            proc = self._run_cli(
                "--build-loader",
                "--eg-only",
                "--profile",
                "release",
                "--out-dir",
                str(out_dir),
            )

            self.assertEqual(
                proc.returncode,
                0,
                f"Loader build {run_number} failed\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}",
            )
            self.assertIn("--eg-only", proc.stdout)

            eg_out = out_dir / "eg2270_loader.bi"
            manifest_path = out_dir / "manifest.json"
            loader_manifest_path = out_dir / "loader_manifest.json"

            self.assertTrue(eg_out.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(loader_manifest_path.is_file())
            self._assert_no_package_artifacts(out_dir)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            loader_manifest = json.loads(
                loader_manifest_path.read_text(encoding="utf-8")
            )

            self.assertIs(manifest["eg_only"], True)
            self.assertIs(manifest["dry_run"], False)
            self.assertIsNone(manifest["package_output"])
            self.assertIsNone(manifest["package_sha256"])
            self.assertIs(manifest["package_verified"], False)
            self.assertIsNone(manifest["verification"])

            self.assertEqual(manifest["input_source"], "unpacked_eg")
            self.assertEqual(
                Path(manifest["input_path"]).resolve(),
                STOCK_MAIN_BI.resolve(),
            )
            self.assertEqual(manifest["input_sha256"], expected_input_sha)
            self.assertEqual(
                manifest["input_payload_sha256"],
                Z52_C120_PROFILE.main_sha256,
            )
            self.assertEqual(manifest["eg_output"], str(eg_out))
            self.assertEqual(
                manifest["eg_sha256"],
                self._sha(eg_out.read_bytes()),
            )
            self.assertEqual(
                manifest["generated_files"],
                [str(eg_out), str(manifest_path)],
            )

            self.assertEqual(manifest["slot_count"], 62)
            self.assertEqual(manifest["physical_site_count"], 109)
            self.assertEqual(manifest["core_service_site_count"], 9)

            validated = verify_loader_manifest(
                loader_manifest_path,
                expected_profile="release",
            )
            self.assertEqual(validated.profile, "release")
            self.assertEqual(validated.slot_count, 62)
            self.assertTrue(validated.verified_loader_main)
            self.assertEqual(validated.loader_main_sha256, manifest["eg_sha256"])

            self.assertIn("loader_id", loader_manifest)
            self.assertTrue(loader_manifest["loader_id"])

            builds.append(
                (
                    eg_out.read_bytes(),
                    loader_manifest["loader_id"],
                )
            )

        self.assertEqual(
            builds[0][0],
            builds[1][0],
            "Release EG-only Loader output must be byte-for-byte deterministic",
        )
        self.assertEqual(
            builds[0][1],
            builds[1][1],
            "Release EG-only Loader ID must be deterministic",
        )


if __name__ == "__main__":
    unittest.main()
