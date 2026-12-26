import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app"))

from prompt_parser import parse_natural_request, slugify  # noqa: E402


class PromptParserTests(unittest.TestCase):
    def test_digit_and_output_noun_batch_count(self):
        r1 = parse_natural_request("generate me 3 silver-haired knights in golden armor", "hero_portrait")
        self.assertEqual(r1["count"], 3)
        self.assertEqual(r1["preset"], "hero_portrait")
        self.assertNotIn("generate me", r1["cleaned_subject"].lower())

        # Explicit "portraits" keeps portrait orientation even when "cinematic" is present
        r2 = parse_natural_request("4 cinematic cyberpunk portraits in rain", "photoreal")
        self.assertEqual(r2["count"], 4)
        self.assertEqual(r2["aspect"], "portrait")

        # Without "portrait", "cinematic" selects wide 16:9
        r_wide = parse_natural_request("cinematic cyberpunk street in neon rain", "photoreal")
        self.assertEqual(r_wide["count"], 1)
        self.assertEqual(r_wide["aspect"], "wide")

    def test_subject_quantity_is_not_hijacked_as_batch_count(self):
        r_fight = parse_natural_request("2 knights fighting each other")
        self.assertEqual(r_fight["count"], 1)
        self.assertIn("2 knights fighting each other", r_fight["cleaned_subject"])

        r_bench = parse_natural_request("3 girls sitting on a bench")
        self.assertEqual(r_bench["count"], 1)
        self.assertIn("3 girls sitting on a bench", r_bench["cleaned_subject"])

        # Explicit output noun ("2 images of 3 knights") -> 2 images, keeping "3 knights"
        r_both = parse_natural_request("2 images of 3 knights fighting")
        self.assertEqual(r_both["count"], 2)
        self.assertEqual(r_both["cleaned_subject"], "3 knights fighting")

    def test_portrait_beats_cinematic_and_background_keywords(self):
        self.assertEqual(parse_natural_request("A cinematic portrait")["aspect"], "portrait")
        self.assertEqual(parse_natural_request("A portrait with a blurred background")["aspect"], "portrait")

    def test_literal_raw_mode_bypasses_all_rewriting(self):
        raw_txt = "generate me 3 waifus in 16:9 neon rain"
        r_raw = parse_natural_request(raw_txt, preset_id="raw")
        self.assertEqual(r_raw["count"], 1)
        self.assertEqual(r_raw["compiled_prompt"], raw_txt)
        self.assertEqual(r_raw["default_negative"], "")

    def test_word_number_and_clamp(self):
        r_pair = parse_natural_request("create a pair of anime heroines on a balcony")
        self.assertEqual(r_pair["count"], 2)

        r_cap = parse_natural_request("generate 25 portraits", count_override=99)
        self.assertEqual(r_cap["count"], 8)

    def test_auto_scenery_upgrade_and_aspect(self):
        r_scene = parse_natural_request("floating cathedral above clouds, scenery only", "anime_illustration")
        self.assertEqual(r_scene["preset"], "scenery")
        self.assertIn("no humans", r_scene["compiled_prompt"])

        r_sq = parse_natural_request("1:1 square character avatar icon")
        self.assertEqual(r_sq["aspect"], "square")
        self.assertEqual((r_sq["width"], r_sq["height"]), (1024, 1024))

    def test_empty_prompt_fallback_and_slugify(self):
        r_empty = parse_natural_request("   ")
        self.assertEqual(r_empty["count"], 1)
        self.assertTrue(len(r_empty["compiled_prompt"]) > 10)
        self.assertEqual(slugify("Hello, World!! 123"), "hello_world_123")
        self.assertEqual(slugify("???"), "creation")


if __name__ == "__main__":
    unittest.main()
