"""Prevent pytest from importing non-test scripts as test modules."""

collect_ignore_glob = [
    "01-*.py",
    "02-*.py",
    "03-*.py",
    "04-*.py",
    "05-*.py",
    "07-*.py",
    "08-*.py",
    "09-*.py",
]
