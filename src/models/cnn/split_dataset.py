from pathlib import Path

# split the clips from create_dataset by recording day, so that the model
# is validated and tested on days that it was not trained on
def split_by_day(clips):
    train, val, test = [], [], []
    split = {"day1": train, "day2": train, "day3": train, "day4": train,
             "day5": val,
             "day6": test}

    for clip in clips:
        # check the first four chars of a filepath
        day = Path(clip["file"]).parent.name[:4]
        if day not in split:
            raise ValueError(f"{clip['file']} is not in a day1 to day6 folder")
        split[day].append(clip)

    return train, val, test
