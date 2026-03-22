import argparse
import yaml
from training.train_diffusion import train
from inference.synthesize import synthesize

def main():
    parser = argparse.ArgumentParser(description="TTS Diffusion Project")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the diffusion vocoder")
    train_parser.add_argument("--config", type=str, default="src/configs/default.yaml", help="Path to config file")
    
    # Synthesize command
    synth_parser = subparsers.add_parser("synthesize", help="Synthesize audio from text")
    synth_parser.add_argument("--text", type=str, required=True, help="Input text for synthesis")
    synth_parser.add_argument("--config", type=str, default="src/configs/default.yaml", help="Path to config file")
    synth_parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    synth_parser.add_argument("--output", type=str, default="output.wav", help="Path to save output audio")
    
    args = parser.parse_args()
    
    if args.command == "train":
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        print("Starting training mode...")
        train(config)
        
    elif args.command == "synthesize":
        print(f"Starting synthesis mode for text: '{args.text}'")
        synthesize(args.text, config_path=args.config, ckpt_path=args.ckpt, output_path=args.output)
        
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
