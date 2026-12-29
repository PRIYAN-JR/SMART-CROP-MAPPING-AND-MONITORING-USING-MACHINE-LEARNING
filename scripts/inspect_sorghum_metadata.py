from zipfile import ZipFile
from pathlib import Path
import csv, io
p=Path('data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip')
with ZipFile(p) as z:
 for n in z.namelist():
  if '/readme.txt' in n.lower() and not n.startswith('__MACOSX/'):
   print(z.read(n).decode('utf-8-sig',errors='replace'))
 for folder in ['rabi 2021-22/Train','rabi 2021-22/Test1','rabi 2022-23/Test2']:
  paths=[n for n in z.namelist() if '/'+folder+'/' in n and n.lower().endswith('.png') and not n.startswith('__MACOSX/') and '/._' not in n]
  print(folder,len(paths),sorted(Path(x).stem for x in paths)[:3],sorted(Path(x).stem for x in paths)[-3:])
 for n in z.namelist():
  if n.lower().endswith('.csv') and not n.startswith('__MACOSX/'):
   rows=list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
   print(Path(n).name, len(rows), list(rows[0].keys()) if rows else [], rows[-1] if rows else '')
