import sys

from echo_infer import EchoInfer
from echo_infer.cli import read_condition, write_video


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python examples/infer_example.py first.png action.npy output.mp4")
    image, action, output = sys.argv[1:]
    infer = EchoInfer.from_pretrained()
    frames = infer.generate(image, "The robot moves the object toward the target.", read_condition(action))
    write_video(frames, output)
