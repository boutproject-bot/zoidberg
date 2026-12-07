import os

# No progress bars in the test output (tests that look at bars replace
# ``tqdm`` by a recorder)
os.environ.setdefault("TQDM_DISABLE", "1")
