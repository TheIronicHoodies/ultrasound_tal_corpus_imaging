'''
Quick checks for the training, validation and testing split. No dataset needed.
Run with: python src/models/cnn/test_split_dataset.py

Based on https://docs.python.org/3/library/unittest.html
'''
import os
import unittest

from split_dataset import split_by_day

def make_clips(*folders):
    return [{"file": os.path.join("data", folder, "001_aud.wav")} for folder in folders]


class TestSplitByDay(unittest.TestCase):
    def test_days_1_to_4_train_day_5_validates_day_6_tests(self):
        clips = make_clips("day1", "day2", "day3", "day4", "day5", "day6")
        train, val, test = split_by_day(clips)
        self.assertEqual((train, val, test), (clips[:4], clips[4:5], clips[5:]))

    # the full dataset's folder for day 1 has a longer name
    def test_day1_no_vid_sync_is_used_for_training(self):
        clips = make_clips("day1_no_vid_sync")
        self.assertEqual(split_by_day(clips), (clips, [], []))

    def test_unknown_folder_is_rejected(self):
        with self.assertRaises(ValueError):
            split_by_day(make_clips("day7"))


if __name__ == "__main__":
    unittest.main()
