from pipeline.profile_changes import profile_changes


def test_lists_changed_lost_and_new_profiles_only():
    before = {"egg": {"fat_g": 9.5}, "pear": {"fat_g": 0.1}, "salsa": {"fat_g": 1.0}}
    after = {"egg": {"fat_g": 9.4}, "pear": {"fat_g": 0.1}, "pasta": {"fat_g": 1.5}}

    changes = profile_changes(before, after)

    assert changes == {
        "egg": ({"fat_g": 9.5}, {"fat_g": 9.4}),
        "pasta": (None, {"fat_g": 1.5}),
        "salsa": ({"fat_g": 1.0}, None),
    }
