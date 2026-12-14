"""Package the evidence with reproducible member names, timestamps and checksums."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def main():
    manifest=ROOT/'raw.sha256'
    raw=sorted(p for p in (ROOT/'raw').rglob('*') if p.is_file())
    manifest.write_text(''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in raw))
    root_files=[p for p in ROOT.iterdir() if p.is_file() and not p.name.startswith('.') and not p.name.startswith('edit-thought-vs-memory-results.zip')]
    paths=sorted(raw+root_files+[p for p in (ROOT/'panels').rglob('*') if p.is_file()])
    archive=ROOT/'edit-thought-vs-memory-results.zip'
    tmp=archive.with_suffix('.partial')
    with ZipFile(tmp,'w') as z:
        for p in paths:
            entry=ZipInfo(p.relative_to(ROOT).as_posix(),date_time=(1980,1,1,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            entry.external_attr=0o100644<<16
            z.writestr(entry,p.read_bytes())
    tmp.replace(archive)
    archive.with_suffix('.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n')
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for p in paths:
            assert z.read(p.relative_to(ROOT).as_posix())==p.read_bytes()
if __name__=='__main__':
    main()
