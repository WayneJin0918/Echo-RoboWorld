# Contributing to Echo-RoboWorld

Thank you for your interest in **Echo-RoboWorld**! We welcome bug reports, documentation improvements, new embodiment/EEF adapters, and ERWBench evaluation submissions.

## Ways to Contribute

- **Bug Reports & Questions**: Open an [Issue](https://github.com/WayneJin0918/Echo-RoboWorld/issues) or start a thread in [Discussions](https://github.com/WayneJin0918/Echo-RoboWorld/discussions).
- **ERWBench Evaluations**: Evaluate your world model on [`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench) and open an issue or PR with your reproducible Visual RSI `2.0-rsi5` scores.
- **Code & Adapters**: Submit a Pull Request targeting `main`. Please keep PRs focused, ensure no machine-specific local paths are hardcoded, and verify imports cleanly:

```bash
python3 -m py_compile src/echo_rw/*.py echo_infer/*.py
```

## License

By contributing, you agree that your contributions will be licensed under the repository's [LICENSE](LICENSE).
