"""Native ESDL transport against shared goldens and frozen host-record bytes.

The host cases were frozen from the archived Python writer before its removal.
No Python format implementation is imported or maintained by these tests.
"""

import array
import copy
import json
from pathlib import Path
import struct
from types import MappingProxyType
import unittest

import eas3l_native as native

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/esdl21"
PACKED_RECORD_KEY = "_easel_packed"


def scene_fixture():
    return json.loads((ROOT / "tests/golden/v4/scene_delta_fixture_input.json").read_text(encoding="utf-8"))


def profile_fixture():
    return json.loads((GOLDEN / "profile_source_fixture_input.json").read_text(encoding="utf-8"))


def profile_scene():
    fixture = scene_fixture()
    for chain, source in zip(fixture["chains"], profile_fixture()):
        chain["prims"][source["prim_index"]]["prim_type"] = 17
        chain["profile_sources"] = [source]
    return fixture


def host_fixture():
    return json.loads((GOLDEN / "host_record_fixture.json").read_text(encoding="utf-8"))


def frozen_record(name):
    return next(case for case in host_fixture()["records"] if case["name"] == name)


def set_path(value, path, replacement):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = replacement


def get_path(value, path):
    for key in path:
        value = value[key]
    return value


class NativeEsdlGoldenTests(unittest.TestCase):
    """Shared codec goldens and direct byte layout checks."""

    def test_shared_ordinary_and_complete_profile_goldens(self):
        for fixture, golden in (
            (scene_fixture(), "scene_delta_fixture.bin"),
            (profile_scene(), "profile_scene_fixture.bin"),
        ):
            with self.subTest(golden=golden):
                actual = native.esdl_pack_scene_delta(
                    fixture["chains"], fixture["removed"], fixture["full_resync"]
                )
                self.assertIsInstance(actual, bytes)
                self.assertEqual(actual, (ROOT / "tests/golden/esdl21" / golden).read_bytes())

    def test_empty_and_removal_envelopes_keep_header_and_padding(self):
        self.assertEqual(
            native.esdl_pack_scene_delta([], [], False),
            struct.pack("<8I", 0x4C445345, 21, 0, 0, 0, 32, 0, 0),
        )
        actual = native.esdl_pack_scene_delta([], [-1, 2**32 + 7], True)
        self.assertEqual(struct.unpack_from("<8I", actual), (0x4C445345, 21, 1, 2, 0, 48, 0, 0))
        self.assertEqual(actual[32:40], struct.pack("<2I", 0xFFFFFFFF, 7))
        self.assertEqual(actual[40:], bytes(8))

    def test_profile_encoding_is_transport_and_preserves_nonfinite_bits(self):
        source = profile_fixture()[0]
        nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000012345678))[0]
        source["units_to_model"] = -0.0
        program = source["program"]
        program.update(format="untrusted", version=99, units="not-admitted", output_slot=0xFFFFFFFF)
        program["instructions"][0]["op"].update(center=[nan, float("-inf")], radius=float("inf"))
        actual = native.esdl_encode_record("profile_sources", [source])
        self.assertEqual(struct.unpack_from("<I", actual)[0], 1)
        self.assertEqual(actual[8:16], struct.pack("<Q", 0x8000000000000000))
        for raw in (struct.pack("<Q", 0x7FF8000012345678), struct.pack("<d", -0.0), struct.pack("<d", float("inf")), struct.pack("<d", float("-inf"))):
            self.assertIn(raw, actual)
        self.assertIn(b"untrusted", actual)
        self.assertEqual(native.esdl_encode_record("profile_sources", []), bytes(4))

    def test_legacy_patch_alias_is_exclusive(self):
        with self.assertRaisesRegex(ValueError, "world_transform_patches and legacy pose_patches are exclusive"):
            native.esdl_pack_scene_delta([], [], False, world_transform_patches=[], pose_patches=[])

class NativeEsdlFrozenHostTests(unittest.TestCase):
    def test_frozen_positive_records_cover_every_host_branch(self):
        fixture = host_fixture()
        self.assertEqual(fixture["format"], "esdl21-host-records-v1")
        cases = fixture["records"]
        self.assertEqual(len(cases), len({case["name"] for case in cases}))
        self.assertEqual({case["kind"] for case in cases}, {"primitive", "modifier", "scope", "spline", "mix", "profile_sources"})
        self.assertEqual({case["record"].get("kind", "faces") for case in cases if case["kind"] == "spline"},
                         {"faces", "tube", "revolve", "ngon", "text", "rail", "screw"})
        for case in cases:
            with self.subTest(case=case["name"]):
                self.assertEqual(native.esdl_encode_record(case["kind"], case["record"]), bytes.fromhex(case["expected_hex"]))

    def test_frozen_patch_and_masked_upsert_packets_keep_alignment(self):
        for case in host_fixture()["packets"]:
            with self.subTest(case=case["name"]):
                actual = native.esdl_pack_scene_delta(*case["args"], **case["kwargs"])
                self.assertEqual(actual, bytes.fromhex(case["expected_hex"]))
                header = struct.unpack_from("<8I", actual)
                self.assertEqual(header[:2], (0x4C445345, 21))
                self.assertEqual(header[3:6], (len(case["args"][1]), len(case["args"][0]), len(actual)))
                prim_count, world_count = header[6:8]
                removed_end = 32 + 4 * header[3]
                table = (removed_end + 15) & ~15
                self.assertEqual(actual[removed_end:table], bytes(table - removed_end))
                data_start = table + 32 * (prim_count + world_count) + 64 * header[4]
                self.assertEqual(data_start % 16, 0)
                for index in range(prim_count):
                    offset = struct.unpack_from("<I", actual, table + index * 32 + 20)[0]
                    self.assertEqual(offset % 16, 0)
                    self.assertLess(data_start + offset, len(actual))
                for index in range(world_count):
                    start = table + (prim_count + index) * 32
                    offset = struct.unpack_from("<I", actual, start + 16)[0]
                    self.assertEqual(offset % 16, 0)
                    self.assertEqual(actual[start + 20:start + 32], bytes(12))
                    self.assertLessEqual(data_start + offset + 128, len(actual))

    def test_full_resync_uses_host_truthiness(self):
        case = next(case for case in host_fixture()["packets"] if case["name"] == "masked-upsert")
        for value in (False, True, 0, 7, [], [False]):
            with self.subTest(value=value):
                args = copy.deepcopy(case["args"])
                args[2] = value
                expected = bytearray.fromhex(case["expected_hex"])
                struct.pack_into("<I", expected, 8, 1 if value else 0)
                self.assertEqual(native.esdl_pack_scene_delta(*args, **case["kwargs"]), bytes(expected))

    def test_wide_rail_joints_keep_full_u32_wire_values(self):
        case = frozen_record("spline-rail-wide-joints")
        actual = native.esdl_encode_record(case["kind"], case["record"])
        self.assertEqual(actual, bytes.fromhex(case["expected_hex"]))
        self.assertEqual(actual[-20:], struct.pack("<5I", 3, 0xFFFFFFFF, 256, 7, 0))

    def test_unsized_radii_and_twists_match_frozen_sequence_values(self):
        visited = set()
        for case in host_fixture()["records"]:
            if case["kind"] != "spline":
                continue
            record = copy.deepcopy(case["record"])
            fields = [key for key in ("poly_radii", "seg_radii", "seg_twists") if key in record]
            if not fields:
                continue
            visited.update(fields)
            for key in fields:
                record[key] = (item for item in record[key])
            with self.subTest(case=case["name"]):
                self.assertEqual(native.esdl_encode_record("spline", record), bytes.fromhex(case["expected_hex"]))
        self.assertEqual(visited, {"poly_radii", "seg_radii", "seg_twists"})

    def test_all_falsy_fence_values_mean_no_fences(self):
        case = frozen_record("modifier-no-slot-no-fences")
        for empty in (False, 0, "", None, [], ()):
            record = dict(case["record"], fence_entries=empty)
            with self.subTest(empty=empty):
                self.assertEqual(native.esdl_encode_record("modifier", record), bytes.fromhex(case["expected_hex"]))

    def test_mapping_records_and_optional_profile_fields_keep_frozen_values(self):
        case = frozen_record("profiles-complete")
        sources = copy.deepcopy(case["record"])
        for index, source in enumerate(sources):
            source["lift"] = MappingProxyType(source["lift"])
            source["program"] = MappingProxyType(source["program"])
            sources[index] = MappingProxyType(source)
        self.assertEqual(native.esdl_encode_record("profile_sources", tuple(sources)), bytes.fromhex(case["expected_hex"]))
        case = frozen_record("profile-null-optionals")
        source = case["record"][0]
        source["program"].pop("origin")
        for loop in source["program"]["instructions"][0]["op"]["loops"]:
            for span in loop["spans"]:
                span.pop("source_id")
        self.assertEqual(native.esdl_encode_record("profile_sources", [source]), bytes.fromhex(case["expected_hex"]))

    def test_cached_records_bypass_raw_fields_and_accept_signed_buffers(self):
        expected = (GOLDEN / "scene_delta_fixture.bin").read_bytes()
        for field, kind in (("prims", "primitive"), ("modifiers", "modifier"), ("curve_splines", "spline")):
            case = frozen_record(kind + "-fixture-first")
            encoded = bytes.fromhex(case["expected_hex"])
            for buffer_kind in ("bytes", "bytearray", "signed-memoryview"):
                fixture = scene_fixture()
                record = fixture["chains"][0][field][0]
                record.clear()
                if buffer_kind == "signed-memoryview":
                    cached = memoryview(array.array("b", (value if value < 128 else value - 256 for value in encoded)))
                elif buffer_kind == "bytearray":
                    cached = bytearray(encoded)
                else:
                    cached = encoded
                record[PACKED_RECORD_KEY] = cached
                with self.subTest(kind=kind, buffer=buffer_kind):
                    self.assertEqual(native.esdl_pack_scene_delta(fixture["chains"], fixture["removed"], fixture["full_resync"]), expected)

    def test_record_encoder_ignores_stale_or_none_cache(self):
        for kind in ("primitive", "modifier", "spline"):
            case = frozen_record(kind + "-fixture-first")
            for cached in (b"stale", None):
                record = dict(case["record"], **{PACKED_RECORD_KEY: cached})
                with self.subTest(kind=kind, cached=cached):
                    self.assertEqual(native.esdl_encode_record(kind, record), bytes.fromhex(case["expected_hex"]))


class NativeEsdlPrimitiveBitTests(unittest.TestCase):
    def test_primitive_nonfinite_f64_values_keep_their_exact_bits(self):
        primitive = scene_fixture()["chains"][0]["prims"][0]
        bits = (0x8000000000000000, 0xFFF8000012345678, 0x7FF0000000000000, 0xFFF0000000000000)
        primitive["world_matrix"][:4] = [struct.unpack("<d", struct.pack("<Q", value))[0] for value in bits]
        self.assertEqual(native.esdl_encode_record("primitive", primitive)[8:40], struct.pack("<4Q", *bits))

class NativeProfileScalarRejectionTests(unittest.TestCase):
    """Strict malformed-profile input remains a native transport contract."""

    def assert_refused(self, source):
        with self.assertRaises(ValueError):
            native.esdl_encode_record("profile_sources", [source])

    def test_profile_integers_do_not_coerce_bool_float_string_or_out_of_range(self):
        paths = (
            ("prim_index",), ("program", "version"), ("program", "output_slot"),
            ("program", "origin", "revision"),
            ("program", "instructions", 4, "op", "a"),
            ("program", "instructions", 4, "op", "b"),
        )
        for path in paths:
            maximum = 2**64 if path[-1] == "revision" else 2**32
            for invalid in (True, 1.0, "1", -1, maximum):
                with self.subTest(path=path, invalid=invalid):
                    source = profile_fixture()[0]
                    set_path(source, path, invalid)
                    self.assert_refused(source)

    def test_profile_numbers_do_not_accept_bool_strings_or_float_protocols(self):
        class FloatLike:
            def __float__(self):
                return 1.0

        paths = (
            ("units_to_model",), ("lift", "depth"), ("lift", "offset"), ("lift", "cap_rounding"),
            ("program", "instructions", 0, "op", "center", 0),
            ("program", "instructions", 0, "op", "radius"),
            ("program", "instructions", 1, "op", "half_extents", 1),
            ("program", "instructions", 2, "op", "normal", 0),
            ("program", "instructions", 4, "op", "width"),
            ("program", "instructions", 3, "op", "loops", 0, "spans", 0, "parameter_start"),
            ("program", "instructions", 3, "op", "loops", 1, "spans", 0, "geometry", "center", 0),
        )
        for path in paths:
            for invalid in (True, "1", FloatLike()):
                with self.subTest(path=path, invalid=type(invalid).__name__):
                    source = profile_fixture()[0]
                    set_path(source, path, invalid)
                    self.assert_refused(source)
        for invalid in (True, "1", FloatLike()):
            source = profile_fixture()[0]
            source["lift"] = {"kind": "REVOLUTION", "axis_u": invalid, "closure": "MATERIAL"}
            self.assert_refused(source)

    def test_profile_text_and_clockwise_stay_strict(self):
        paths = (
            ("program", "format"), ("program", "units"), ("program", "output_id"),
            ("program", "origin", "document_id"), ("program", "origin", "authoring_output_id"),
            ("program", "instructions", 0, "id"), ("program", "instructions", 0, "source_ids", 0),
            ("program", "instructions", 3, "op", "operation_id"),
            ("program", "instructions", 3, "op", "loops", 0, "spans", 0, "role"),
            ("program", "instructions", 3, "op", "loops", 0, "spans", 0, "source_id"),
        )
        for path in paths:
            for invalid in (False, 1, b"text"):
                with self.subTest(path=path, invalid=invalid):
                    source = profile_fixture()[0]
                    set_path(source, path, invalid)
                    self.assert_refused(source)
        path = ("program", "instructions", 3, "op", "loops", 1, "spans", 0, "geometry", "clockwise")
        for invalid in (0, 1, "false", None):
            source = profile_fixture()[0]
            set_path(source, path, invalid)
            self.assert_refused(source)

    def test_unknown_fields_missing_fields_and_tags_are_not_dropped(self):
        record_paths = (
            (), ("lift",), ("program",), ("program", "origin"),
            ("program", "instructions", 0), ("program", "instructions", 0, "op"),
            ("program", "instructions", 3, "op", "loops", 0),
            ("program", "instructions", 3, "op", "loops", 0, "spans", 0),
            ("program", "instructions", 3, "op", "loops", 0, "spans", 0, "geometry"),
        )
        for path in record_paths:
            with self.subTest(extra=path):
                source = profile_fixture()[0]
                get_path(source, path)["unexpected"] = None
                self.assert_refused(source)
        for path in (("prim_index",), ("program", "instructions"), ("lift", "depth"), ("program", "instructions", 0, "op", "radius")):
            with self.subTest(missing=path):
                source = profile_fixture()[0]
                del get_path(source, path[:-1])[path[-1]]
                self.assert_refused(source)
        for path in (("lift", "kind"), ("program", "instructions", 0, "op", "kind"), ("program", "instructions", 4, "op", "boolean"), ("program", "instructions", 3, "op", "loops", 0, "spans", 0, "geometry", "kind")):
            with self.subTest(tag=path):
                source = profile_fixture()[0]
                set_path(source, path, "UNKNOWN")
                self.assert_refused(source)




if __name__ == "__main__":
    unittest.main()
