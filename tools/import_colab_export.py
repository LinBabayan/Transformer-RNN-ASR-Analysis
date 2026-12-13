"""Merge the original compact Colab export into the repository (no training).
Usage: python tools/import_colab_export.py /path/to/SpeechLens_Final_Experiments.zip
"""
import argparse
import shutil
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def wanted(parts):
    if not parts or any(p in ('.', '..', 'transformer_no_pos') for p in parts):
        return False
    if any(p.startswith('EXP004') for p in parts):
        return False
    if parts[0] == 'checkpoints':
        return len(parts) == 3 and parts[1] in ('lstm', 'transformer') and parts[2] == 'best.pt'
    if parts[0] == 'data':
        return len(parts) == 2 and parts[-1].endswith('.csv')
    return parts[0] in ('configs', 'results', 'results_epoch15', 'results_epoch50', 'figures') and Path(parts[-1]).suffix.lower() in ('.csv', '.json', '.png', '.npy', '.npz', '.txt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        selected = []
        for member in z.infolist():
            path = PurePosixPath(member.filename)
            parts = path.parts
            if member.is_dir() or path.is_absolute() or '\\' in member.filename or not parts or parts[0] != 'SpeechLens':
                continue
            rel = parts[1:]
            if not wanted(rel):
                continue
            out = ROOT.joinpath(*rel)
            if not out.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f'Unsafe path: {member.filename}')
            selected.append((member, out))
        expected = {ROOT/'checkpoints'/name/'best.pt' for name in ('lstm','transformer')}
        present = {out for _, out in selected}
        if not expected <= present:
            raise ValueError('Expected both compact best.pt files. Use SpeechLens_Final_Experiments.zip, not an earlier export.')
        bad = z.testzip()
        if bad:
            raise ValueError(f'Corrupted ZIP member: {bad}')
        for member, out in selected:
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, out.open('wb') as dst:
                shutil.copyfileobj(src, dst)
    (ROOT/'results'/'IMPORTED_EXPORT.txt').write_text(f'Imported original files from {args.archive.name}. The notebook-derived summaries in matching paths were replaced by original exported files.\n')
    print(f'Imported {len(selected)} files into {ROOT}')
    for name in ('lstm','transformer'):
        p = ROOT/'checkpoints'/name/'best.pt'
        print(f'{name}: {p.stat().st_size / 1e6:.2f} MB')
    print('Repository ready. Audio archives, feature caches, optimizer states and partial ablation were excluded.')


if __name__ == '__main__':
    main()
