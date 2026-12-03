import json
from pathlib import Path
import requests,yaml
from rdkit import Chem
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
root=Path('/root/bioemu2/negative_controls_20261128')
base=Path('/root/bioemu2')
brd=yaml.safe_load((base/'T1_preparation/systems/3MXF_system.yaml').read_text())['entities'][0]['sequence']
wdr=yaml.safe_load((base/'binary_positive_20261128/systems/4QL1_system.yaml').read_text())['entities'][0]['sequence']
d=MMCIF2Dict(str(root/'raw/7JTP.cif'))
vhl=next(seq.replace('\n','') for chain,seq in zip(d['_entity_poly.pdbx_strand_id'],d['_entity_poly.pdbx_seq_one_letter_code_can']) if chain=='L')
assert len(vhl)==162
j=MMCIF2Dict(str(root/'raw/JQ1_ccd.cif'))
jq1=next(v for t,v in zip(j['_pdbx_chem_comp_descriptor.type'],j['_pdbx_chem_comp_descriptor.descriptor']) if t=='SMILES_CANONICAL')
m=Chem.MolFromSmiles(jq1)
assert Chem.FindMolChiralCenters(m)==[(9,'S')]
m.GetAtomWithIdx(9).InvertChirality()
minus=Chem.MolToSmiles(m)
assert Chem.FindMolChiralCenters(Chem.MolFromSmiles(minus))[0][1]=='R'
def pubchem(cid):
 r=requests.get(f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/IsomericSMILES,InChIKey/JSON',timeout=60);r.raise_for_status()
 return r.json()['PropertyTable']['Properties'][0]
vhl1=pubchem(122529139);ms67n=pubchem(164886628)
assert vhl1['InChIKey']=='JAHUHEDUDMTTTF-COWZOJLOSA-N'
assert ms67n['InChIKey']=='HBHSDSLZXDASLT-QNNIUDCHSA-N'
assert Chem.MolFromSmiles(vhl1['SMILES']) and Chem.MolFromSmiles(ms67n['SMILES'])
for name,protein,ligand in [
 ('BRD4_VHL1',brd,{'smiles':vhl1['SMILES']}),
 ('WDR5_JQ1',wdr,{'ccd_code':'JQ1'}),
 ('BRD4_minusJQ1',brd,{'smiles':minus}),
 ('VHL_MS67N',vhl,{'smiles':ms67n['SMILES']}),
 ('VHL_MS67',vhl,{'ccd_code':'X6M'}),
 ('VHL_VHL1',vhl,{'smiles':vhl1['SMILES']}),
]:
 system={'entities':[{'entity_type':'protein','sequence':protein,'asym_ids':['A']},{'entity_type':'ligand',**ligand,'asym_ids':['B']}],'bonds':[]}
 (root/'systems'/f'{name}.yaml').write_text(yaml.safe_dump(system,sort_keys=False))
prov={'vhl1':{'pubchem_cid':122529139,**vhl1},'ms67n':{'pubchem_cid':164886628,**ms67n},'minus_jq1':{'source':'R-enantiomer by inversion of sole S center in JQ1 CCD canonical SMILES','smiles':minus},'sequences':{'BRD4_BD1':len(brd),'WDR5':len(wdr),'VHL':len(vhl)}}
(root/'chemical_provenance.json').write_text(json.dumps(prov,indent=2))
print(json.dumps({k:v for k,v in prov.items() if k=='sequences'},indent=2))
print('JQ1 enantiomer',minus)
