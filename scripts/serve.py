"""Warm local models before starting Streamlit to avoid cold-load memory spikes."""
import argparse
import sys
from src.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--warm',action='store_true')
    args = parser.parse_args()
    if args.warm:
        print('Loading local models before the browser connects...',flush=True)
        from src.embeddings import get_encoder
        from src.rag_pipeline import load_generator
        get_encoder()
        load_generator()
        print('Models ready.',flush=True)
    from streamlit.web import cli
    sys.argv = ['streamlit','run',str(ROOT/'app/streamlit_app.py'),
                f'--server.port={args.port}','--server.address=127.0.0.1','--server.headless=true']
    cli.main()


if __name__ == '__main__': main()
