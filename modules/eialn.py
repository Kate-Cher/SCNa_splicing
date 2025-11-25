import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
from Bio import SeqIO, AlignIO
from Bio.Seq import Seq
import subprocess
from collections import defaultdict
import warnings
warnings.simplefilter('ignore')
from itertools import combinations
import matplotlib as mpl
from io import StringIO

from scipy.cluster.hierarchy import linkage,dendrogram
from Bio.Phylo.TreeConstruction import DistanceCalculator
from Bio.Align import substitution_matrices
import biotite.application.clustalo
import biotite.sequence
import biotite.sequence.io.fasta as fasta_io

import subprocess
import requests

class Aln():
    GENOME = None
    
    @classmethod
    def set_genome(cls,mask='/gss/dplab/data/common/genomes/GRCh38/annotation/GRCh38/GRCh38.fa',
                   addchr=True, override=False,obj=None,singlefasta=True): #path to chrom fasta files
        if obj is not None:
            Aln.GENOME = obj
            return
        if Aln.GENOME is None or override:
            if singlefasta:
                Aln.GENOME = SeqIO.to_dict(SeqIO.parse(mask, "fasta"))
                keys = list(Aln.GENOME.keys())
                for key in keys:
                    if '_' in key:
                        Aln.GENOME.pop(key, None)
                    else:
                        Aln.GENOME[key] = Aln.GENOME[key].seq
            else:
                Aln.GENOME = dict()
                for file in glob.glob(mask):
                    chrn = SeqIO.read(file, 'fasta')
                    key = chrn.id if not addchr else f'chr{chrn.id}'
                    Aln.GENOME[key] = chrn.seq       
    
    def __init__(self,exons,introns,sequences=None):
        self.exons = exons # dict with tuples of strings (exons)
        self.introns = introns # dict with tuples of strings (introns)
        self.sequences = sequences # dict with (strand, start codon position) of genes, 
        self.protein = self.get_protein() # dict of strings (aa sequence)
        self.msa = None
        self.msascore = None
        self.ntmsa = None
        self.ntmapping = None
        self.gtf = None
        
    def get_protein(self):
        d = dict()
        for key,dna in self.exons.items():
            if key == '1seaHare_fgfr4':
                prot = 'MLDERLENKKRIGNIGGQEWDAEKKAPYFLRSPDRALLALEGESVKLRCKAYGYPKPYLVWYKNGTQIHAHENERFKIRKNSLVISRAEIEDSGRYSCHVYNQHGQEWVHFTLFVGNQTMMDKHLGILDEFYYEYNDTRSLEEKQKLQWSDRMNFVRLKLGQATSYVRLECPAKGTPRPNTRWLKNGIPVEEMDDERLTKKRWSLSIADLVLNDAGNYTCIVSNVHGSLNWTYQLEIVQRMPHVPIIEQPQNQTVRVGETAIFSCSIQVSDTQPHIQWLKHLPKNGSYKNEEGQQYVQVIKMGTIDDSNPEELIMYNVTKEDEAKYTCLVQNAIGPAARSAYLVVIDDDDKRVGSTAASVSQEKSTLVPIVIVVSTAILLMLLVVGVLFCVYRHYKRKHSMVQRHTKRIIIMKPNDLYYHSKDPDAIAPLMVPHVRMVEEPYSSGSRGGRRRRLSSDTTELSEYNMPLDAKWEFPRERLTLGTRLGEGAFGLVVKGEATGILSNSTSSVTVAVKMLKKDATDREMMDLIREMETMKLIGKNKNIINLLGCCTQRGPLYVIVEFAPHGNLRDFLKKHRPPNPSCPPSSTEYEQPILSGDGELKALTQKDLISFAFQVARGMEYLASKKCIHRDLAARNVLVAEDYVLKLADFGLTRNLQQFDYYRKTTDGRLPVKWMAPEALFDRKYTSKSDVWSYGVLLWEIFTLGGNPYPSVPVEALFGLLKEGHRMKRPPYASTKMYGIMENCWQEDPGKRSCFKTLVQELDSMLTSSLNDEAYLHLEPFESPMSTSDSQYSSMSHSSTSSAPSCGQSSGDNSVIE'
            else:
                prot = Seq('').join(dna).translate().rstrip('*')
            d[key] = str(prot)
        return d


    @staticmethod
    def gtf2fa(g):
        res = []
        for key,df in g.groupby(['gene_name','transcript_id','chrn','strand']):
            prev=None
            for _,row in df.iterrows():
                if prev is not None:
                    res.append([*key,prev,row.start-1,'intron'])
                res.append([*key,row.start,row.end,'exon'])
                prev = row.end+1
        g = pd.DataFrame(res,columns=['gene_name','transcript_id','chrn','strand','start','end','type'])        
        def func(row):
            s = Aln.GENOME[row.chrn][row.start-1:row.end]
            if row.strand=='-':
                s = s.reverse_complement()
            return s
        g['seq'] = g.apply(func,1).astype('str')
        
        #reverse order of fragments for second strand
        ind = g.reset_index().groupby(['transcript_id','strand']).index.agg(list).reset_index()
        ind.loc[ind.strand=='-','index'] = ind.loc[ind.strand=='-','index'].apply(lambda x: x[::-1])
        ind = [i for item in ind['index'] for i in item]
        return g.loc[ind]

    @staticmethod
    def from_gtf(genelist,gtf):
        g = gtf[(gtf.type=='CDS')&(gtf.gene_name.isin(genelist))&
                (gtf.tag.fillna('').str.contains("MANE_Select"))]
        sequences = g.groupby(['gene_name','strand']).agg({'start':min,'end':max}).reset_index()
        sequences.loc[sequences.strand=='-','start'] = sequences.loc[sequences.strand=='-','end']
        sequences = sequences.set_index('gene_name')[['strand','start']].apply(tuple,1).to_dict()
        g = g.sort_values(['transcript_id','start','end'])[['gene_name','transcript_id',
                                                            'chrn','strand',
                                                            'start','end']].reset_index(drop=True)
        dna = Aln.gtf2fa(g)
        exons = dna[dna.type=='exon'].groupby(['gene_name']).seq.agg(tuple).to_dict()
        introns = dna[dna.type=='intron'].groupby(['gene_name']).seq.agg(tuple).to_dict()
        return Aln(exons,introns,sequences=sequences)

    @staticmethod
    def from_gtf_diff_org(genelist,gtf):
        g = gtf[(gtf.type=='CDS')&(gtf.gene_name.isin(genelist))&
                (gtf.tag.fillna('').str.contains("MANE_Select"))]
        sequences = g.groupby(['gene_name','strand']).agg({'start':min,'end':max}).reset_index()
        sequences.loc[sequences.strand=='-','start'] = sequences.loc[sequences.strand=='-','end']
        sequences = sequences.set_index('gene_name')[['strand','start']].apply(tuple,1).to_dict()
        g = g.sort_values(['transcript_id','start','end'])[['gene_name','transcript_id',
                                                            'chrn','strand',
                                                            'start','end']].reset_index(drop=True)
        dna = Aln.gtf2fa(g)
        exons = dna[dna.type=='exon'].groupby(['gene_name']).seq.agg(tuple).to_dict()
        introns = dna[dna.type=='intron'].groupby(['gene_name']).seq.agg(tuple).to_dict()
        return Aln(exons,introns,sequences=sequences)


    @staticmethod
    def from_ensembl_tr_ids(ensg_dict):

        def get_exon_coordinates(transcript_id):
            if not transcript_id.startswith('F58A3.2a.1') and not transcript_id.startswith('XM_022225091.1') and not transcript_id.startswith('XM_054910271'):             # If to check for c elegans transcript respose (transcripts shouln't by splitted)
                base_url = "https://rest.ensembl.org"
                endpoint = f"/lookup/id/{transcript_id}?expand=1;content-type=application/json"
                response = requests.get(base_url + endpoint)
            else:
                base_url = "https://rest.ensembl.org"
                endpoint = f"/lookup/id/{transcript_id}?expand=1;content-type=application/json"
                response = requests.get(base_url + endpoint)

            if response.status_code == 200:
                transcript_info = response.json()
                transcript_end = transcript_info.get('end')
                transcript_start = transcript_info.get('start')
                exons = transcript_info.get('Exon', [])
                translation_start = transcript_info.get('Translation', [])['start']
                translation_end = transcript_info.get('Translation', [])['end']
                # print(translation_start, translation_end)
                exon_coords = []
                for exon in exons:
                    exon_coords.append({
                        'start': exon['start'],
                        'end': exon['end'],
                        'strand': exon['strand'],
                        'chr': exon['seq_region_name']
                    })

                exon_coords = pd.DataFrame(exon_coords)

                if exon_coords['strand'][0] == 1:
                    strand = '+'
                    exon_coords['start_corr'] = np.where(exon_coords['start'] < translation_start, translation_start,
                                                         exon_coords['start'])
                    exon_coords['end_corr'] = np.where(exon_coords['end'] > translation_end, translation_end,
                                                       exon_coords['end'])
                    exon_coords['diff'] = exon_coords['end_corr'] - exon_coords['start_corr']
                    exon_coords = exon_coords.loc[exon_coords['diff'] > 0]
                    exon_coords['start_corr'] = exon_coords['start_corr'] - transcript_start
                    exon_coords['end_corr'] = exon_coords['end_corr'] - transcript_start + 1
                    exon_coords = exon_coords.loc[:, ['chr', 'start_corr', 'end_corr', 'strand']].rename(
                        columns={'start_corr': 'start', 'end_corr': 'end'})
                    exon_coords['sequence'] = transcript_id.split('.')[0]
                    exon_coords = exon_coords.reset_index()
                    exon_coords['intron_start'] = exon_coords['end'].shift(1)
                    seq_id = {transcript_id.split('.')[0]: (strand, translation_start)}
                    exon_coords.loc[exon_coords['index'] == max(exon_coords['index']), 'end'] = exon_coords.loc[
                                                                                                    exon_coords[
                                                                                                        'index'] == max(
                                                                                                        exon_coords[
                                                                                                            'index']), 'end'] - 3
                    return (exon_coords, seq_id)
                elif exon_coords['strand'][0] == -1:
                    strand = '-'
                    exon_coords['start_corr'] = np.where(exon_coords['start'] < translation_start, translation_start,
                                                         exon_coords['start'])
                    exon_coords['end_corr'] = np.where(exon_coords['end'] > translation_end, translation_end,
                                                       exon_coords['end'])
                    exon_coords['diff'] = exon_coords['end_corr'] - exon_coords['start_corr']
                    exon_coords = exon_coords.loc[exon_coords['diff'] > 0]
                    exon_coords['start_corr'] = transcript_end - exon_coords['start_corr'] + 1
                    exon_coords['end_corr'] = transcript_end - exon_coords['end_corr']
                    exon_coords = exon_coords.loc[:, ['chr', 'start_corr', 'end_corr', 'strand']].rename(
                        columns={'start_corr': 'end', 'end_corr': 'start'})
                    exon_coords['sequence'] = transcript_id.split('.')[0]
                    exon_coords = exon_coords.reset_index()
                    exon_coords['intron_start'] = exon_coords['end'].shift(1)
                    seq_id = {transcript_id.split('.')[0]: (strand, translation_end)}
                    exon_coords.loc[exon_coords['index'] == max(exon_coords['index']), 'end'] = exon_coords.loc[
                                                                                                    exon_coords[
                                                                                                        'index'] == max(
                                                                                                        exon_coords[
                                                                                                            'index']), 'end'] - 3
                    return (exon_coords, seq_id)
                else:
                    print('Smth wrong with strand')
            else:
                print(f"Failed to fetch transcript data: {response.status_code} - {response.reason}")
                return None

        def get_cds(canonical_transcript_id, exon_coordinates):
            if not canonical_transcript_id.startswith('F58A3.2a.1') and not canonical_transcript_id.startswith('XM_022225091.1') and not canonical_transcript_id.startswith('XM_054910271'):
                base_url = "https://rest.ensembl.org"
                endpoint = f"/sequence/id/{canonical_transcript_id}?content-type=text/plain"
                response = requests.get(base_url + endpoint)
            else:
                base_url = "https://rest.ensembl.org"
                endpoint = f"/sequence/id/{canonical_transcript_id}?content-type=text/plain"
                response = requests.get(base_url + endpoint)

            if response.status_code == 200:
                seq = response.text

                def get_seq_part(row):
                    return seq[row['start']:row['end']]

                def get_intron_seq_part(row):
                    # print(int(row['intron_start']),int(row['end']))
                    return seq[int(row['intron_start']):int(row['start'])]

                exon_coordinates['seq'] = exon_coordinates.apply(get_seq_part, axis=1)

                if len(exon_coordinates) > 1:
                    intron_coords = exon_coordinates[1:].reset_index(drop=True)
                    intron_coords['intron_seq'] = intron_coords.apply(get_intron_seq_part, axis=1)
                else:
                    intron_coords = pd.DataFrame(columns=['intron_seq'])

                if canonical_transcript_id == 'XM_013087075.2':
                    exon_coordinates = pd.read_csv('~/skoltech/fgfr/apl_exons.tsv', sep='\t')
                    intron_coordinates = pd.read_csv('~/skoltech/fgfr/apl_introns.tsv', sep='\t')

                if len(''.join(exon_coordinates['seq'])) % 3 == 1:
                    exon_coordinates['seq'][len(exon_coordinates) - 1] = exon_coordinates['seq'][len(exon_coordinates) - 1][:-1]
                elif len(''.join(exon_coordinates['seq'])) % 3 == 2:
                    exon_coordinates['seq'][len(exon_coordinates) - 1] = exon_coordinates['seq'][len(exon_coordinates) - 1][:-2]


                return (exon_coordinates.reset_index(drop=True), intron_coords)
            else:
                print(f"Error: {response.status_code}")

        def get_Ensg_prot(exon_seq_table, canonical_transcript_id):
            if canonical_transcript_id == 'XM_013087075.2':
                protein_seq = biotite.sequence.ProteinSequence('MLDERLENKKRIGNIGGQEWDAEKKAPYFLRSPDRALLALEGESVKLRCKAYGYPKPYLVWYKNGTQIHAHENERFKIRKNSLVISRAEIEDSGRYSCHVYNQHGQEWVHFTLFVGNQTMMDKHLGILDEFYYEYNDTRSLEEKQKLQWSDRMNFVRLKLGQATSYVRLECPAKGTPRPNTRWLKNGIPVEEMDDERLTKKRWSLSIADLVLNDAGNYTCIVSNVHGSLNWTYQLEIVQRMPHVPIIEQPQNQTVRVGETAIFSCSIQVSDTQPHIQWLKHLPKNGSYKNEEGQQYVQVIKMGTIDDSNPEELIMYNVTKEDEAKYTCLVQNAIGPAARSAYLVVIDDDDKRVGSTAASVSQEKSTLVPIVIVVSTAILLMLLVVGVLFCVYRHYKRKHSMVQRHTKRIIIMKPNDLYYHSKDPDAIAPLMVPHVRMVEEPYSSGSRGGRRRRLSSDTTELSEYNMPLDAKWEFPRERLTLGTRLGEGAFGLVVKGEATGILSNSTSSVTVAVKMLKKDATDREMMDLIREMETMKLIGKNKNIINLLGCCTQRGPLYVIVEFAPHGNLRDFLKKHRPPNPSCPPSSTEYEQPILSGDGELKALTQKDLISFAFQVARGMEYLASKKCIHRDLAARNVLVAEDYVLKLADFGLTRNLQQFDYYRKTTDGRLPVKWMAPEALFDRKYTSKSDVWSYGVLLWEIFTLGGNPYPSVPVEALFGLLKEGHRMKRP')
            else:
                protein_seq = biotite.sequence.NucleotideSequence(''.join(list(exon_seq_table['seq']))).translate(
                complete=True)
            return str(protein_seq).rstrip('*')

        def get_gene_id_info(canonical_transcript_id):
            #canonical_transcript_id = get_canonical_transcript(gene_id)
            if canonical_transcript_id:
                exon_coords, sequence_id = get_exon_coordinates(canonical_transcript_id)
                exon_coords = pd.DataFrame(exon_coords)
                exon_coords, intron_coords = get_cds(canonical_transcript_id, exon_coords)
                exons = {canonical_transcript_id.split('.')[0]: tuple(exon_coords['seq'])}
                introns = {canonical_transcript_id.split('.')[0]: tuple(intron_coords['intron_seq'])}
                protein_seq = get_Ensg_prot(exon_coords, canonical_transcript_id)

            return (exons, introns, sequence_id, protein_seq)

        all_exons = {}
        all_introns = {}
        all_seq_ids = {}
        all_prot_seq = {}
        for gene_name in ensg_dict.keys():
            gene_id = ensg_dict[gene_name]
            exs, introns, seq_id, prot_seq = get_gene_id_info(gene_id)
            for key in exs.keys():
                all_exons[gene_name] = exs[key]
                all_introns[gene_name] = introns[key]
                all_seq_ids[gene_name] = seq_id[key]
                all_prot_seq[gene_name] = prot_seq
                
        return Aln(exons=all_exons,introns=all_introns,sequences=all_seq_ids)

    @staticmethod
    def from_ensembl_ids(ensg_dict):

        def get_canonical_transcript(gene_id):
            base_url = "https://rest.ensembl.org"
            endpoint = f"/lookup/id/{gene_id}?expand=1;content-type=application/json"

            response = requests.get(base_url + endpoint)

            if response.status_code == 200:
                gene_info = response.json()
                # Check for the canonical transcript
                canonical_transcript_id = gene_info.get('canonical_transcript')

                if canonical_transcript_id:
                    print(f"Canonical Transcript ID for {gene_id}: {canonical_transcript_id}")
                    return canonical_transcript_id
                else:
                    print(f"No canonical transcript found for {gene_id}.")
                    return None
            else:
                print(f"Failed to fetch gene data: {response.status_code} - {response.reason}")
                return None

        def get_exon_coordinates(transcript_id):
            if not transcript_id.startswith('WBGene0'):
                base_url = "https://rest.ensembl.org"
                endpoint = f"/lookup/id/{transcript_id.split('.')[0]}?expand=1;content-type=application/json"
            else:
                base_url = "https://rest.ensembl.org"
                endpoint = f"/lookup/id/{transcript_id}?expand=1;content-type=application/json"
            response = requests.get(base_url + endpoint)

            response = requests.get(base_url + endpoint)

            if response.status_code == 200:
                transcript_info = response.json()
                transcript_end = transcript_info.get('end')
                transcript_start = transcript_info.get('start')
                exons = transcript_info.get('Exon', [])
                translation_start = transcript_info.get('Translation', [])['start']
                translation_end = transcript_info.get('Translation', [])['end']
                # print(translation_start, translation_end)
                exon_coords = []
                for exon in exons:
                    exon_coords.append({
                        'start': exon['start'],
                        'end': exon['end'],
                        'strand': exon['strand'],
                        'chr': exon['seq_region_name']
                    })

                exon_coords = pd.DataFrame(exon_coords)

                if exon_coords['strand'][0] == 1:
                    strand = '+'
                    exon_coords['start_corr'] = np.where(exon_coords['start'] < translation_start, translation_start,
                                                         exon_coords['start'])
                    exon_coords['end_corr'] = np.where(exon_coords['end'] > translation_end, translation_end,
                                                       exon_coords['end'])
                    exon_coords['diff'] = exon_coords['end_corr'] - exon_coords['start_corr']
                    exon_coords = exon_coords.loc[exon_coords['diff'] > 0]
                    exon_coords['start_corr'] = exon_coords['start_corr'] - transcript_start
                    exon_coords['end_corr'] = exon_coords['end_corr'] - transcript_start + 1
                    exon_coords = exon_coords.loc[:, ['chr', 'start_corr', 'end_corr', 'strand']].rename(
                        columns={'start_corr': 'start', 'end_corr': 'end'})
                    exon_coords['sequence'] = transcript_id.split('.')[0]
                    exon_coords = exon_coords.reset_index()
                    exon_coords['intron_start'] = exon_coords['end'].shift(1)
                    seq_id = {transcript_id.split('.')[0]: (strand, translation_start)}
                    exon_coords.loc[exon_coords['index'] == max(exon_coords['index']), 'end'] = exon_coords.loc[
                                                                                                    exon_coords[
                                                                                                        'index'] == max(
                                                                                                        exon_coords[
                                                                                                            'index']), 'end'] - 3
                    return (exon_coords, seq_id)
                elif exon_coords['strand'][0] == -1:
                    strand = '-'
                    exon_coords['start_corr'] = np.where(exon_coords['start'] < translation_start, translation_start,
                                                         exon_coords['start'])
                    exon_coords['end_corr'] = np.where(exon_coords['end'] > translation_end, translation_end,
                                                       exon_coords['end'])
                    exon_coords['diff'] = exon_coords['end_corr'] - exon_coords['start_corr']
                    exon_coords = exon_coords.loc[exon_coords['diff'] > 0]
                    exon_coords['start_corr'] = transcript_end - exon_coords['start_corr'] + 1
                    exon_coords['end_corr'] = transcript_end - exon_coords['end_corr']
                    exon_coords = exon_coords.loc[:, ['chr', 'start_corr', 'end_corr', 'strand']].rename(
                        columns={'start_corr': 'end', 'end_corr': 'start'})
                    exon_coords['sequence'] = transcript_id.split('.')[0]
                    exon_coords = exon_coords.reset_index()
                    exon_coords['intron_start'] = exon_coords['end'].shift(1)
                    seq_id = {transcript_id.split('.')[0]: (strand, translation_end)}
                    exon_coords.loc[exon_coords['index'] == max(exon_coords['index']), 'end'] = exon_coords.loc[
                                                                                                    exon_coords[
                                                                                                        'index'] == max(
                                                                                                        exon_coords[
                                                                                                            'index']), 'end'] - 3
                    return (exon_coords, seq_id)
                else:
                    print('Smth wrong with strand')
            else:
                print(f"Failed to fetch transcript data: {response.status_code} - {response.reason}")
                return None

        def get_cds(canonical_transcript_id, exon_coordinates):
            if not canonical_transcript_id.startswith('WBGene0'):
                base_url = "https://rest.ensembl.org"
                endpoint = f"/sequence/id/{canonical_transcript_id.split('.')[0]}?content-type=text/plain"
                response = requests.get(base_url + endpoint)
            else:
                base_url = "https://rest.ensembl.org"
                endpoint = f"/sequence/id/{canonical_transcript_id}?content-type=text/plain"
                response = requests.get(base_url + endpoint)
                
            if response.status_code == 200:
                seq = response.text

                def get_seq_part(row):
                    return seq[row['start']:row['end']]

                def get_intron_seq_part(row):
                    # print(int(row['intron_start']),int(row['end']))
                    return seq[int(row['intron_start']):int(row['start'])]

                exon_coordinates['seq'] = exon_coordinates.apply(get_seq_part, axis=1)
                if len(exon_coordinates) > 1:
                    intron_coords = exon_coordinates[1:].reset_index(drop=True)
                    intron_coords['intron_seq'] = intron_coords.apply(get_intron_seq_part, axis=1)
                else:
                    intron_coords = pd.DataFrame(columns=['intron_seq'])

                return (exon_coordinates.reset_index(drop=True), intron_coords)
            else:
                print(f"Error: {response.status_code}")

        def get_Ensg_prot(exon_seq_table):
            protein_seq = biotite.sequence.NucleotideSequence(''.join(list(exon_seq_table['seq']))).translate(
                complete=True)
            return str(protein_seq).rstrip('*')

        def get_gene_id_info(gene_id):
            canonical_transcript_id = get_canonical_transcript(gene_id)
            if canonical_transcript_id:
                exon_coords, sequence_id = get_exon_coordinates(canonical_transcript_id)
                exon_coords = pd.DataFrame(exon_coords)
                exon_coords, intron_coords = get_cds(canonical_transcript_id, exon_coords)
                exons = {canonical_transcript_id.split('.')[0]: tuple(exon_coords['seq'])}
                introns = {canonical_transcript_id.split('.')[0]: tuple(intron_coords['intron_seq'])}
                protein_seq = get_Ensg_prot(exon_coords)
            return (exons, introns, sequence_id, protein_seq)

        all_exons = {}
        all_introns = {}
        all_seq_ids = {}
        all_prot_seq = {}
        for gene_name in ensg_dict.keys():
            gene_id = ensg_dict[gene_name]
            exs, introns, seq_id, prot_seq = get_gene_id_info(gene_id)
            for key in exs.keys():
                all_exons[gene_name] = exs[key]
                all_introns[gene_name] = introns[key]
                all_seq_ids[gene_name] = seq_id[key]
                all_prot_seq[gene_name] = prot_seq

        return Aln(exons=all_exons, introns=all_introns, sequences=all_seq_ids)


    def clustal(self):
        fasta = []
        for key, seq in self.protein.items():
            fasta.append('>' + key)
            fasta.append(seq)
        fasta = '\n'.join(fasta)
        # src = 'source ~/.conda_init'
        # src = 'source /gss/home/l.zavileisky.ext/Programs/miniconda3/etc/profile.d/conda.sh'
        # command = f'{src} && conda activate clustal && clustalo -i - --outfmt fa --wrap {1000000}'
        command = f'clustalo -i - --outfmt fa --wrap {1000000}'
        p = subprocess.Popen(command, shell=True, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        res = p.communicate(input=fasta.encode())
        maf = res[0].decode()
        if not maf:
            print(res[1].decode())
            return
        res = dict()
        for rec in maf[1:].split('>'):
            key, seq, _ = rec.split('\n')
            seq = list(seq.rstrip('\n'))
            res[key] = seq
        self.msa = pd.DataFrame(res).transpose()

    def get_scores(self, matrix="BLOSUM62",smooth=5):
        mat = substitution_matrices.load(matrix)
        #ind = [i if i!='*' else '-' for i in mat.alphabet]
        ind = list(mat.alphabet)
        mat = pd.DataFrame(mat,index=ind,columns=ind).rename(columns={'*':'-'},index={'*':'-'})
        
        def _scores(ind1,ind2,mat):
            return [mat.loc[i1,i2] for i1,i2 in zip(ind1,ind2)]
            
        colscore = []
        for i,j in combinations(self.msa.index,2):
            colscore.append(_scores(self.msa.loc[i],self.msa.loc[j],mat))
        score = pd.DataFrame(colscore).apply(np.mean)
        def slidingsmooth(x,size):
            if size<1:
                return x
            res = []
            for i in range(1,size+1):
                res.append(np.mean(x[:i]))
            for i in range(size+1,len(x)+1):
                res.append(np.mean(x[i-size:i]))
            return res
        self.msascore = slidingsmooth(score,smooth)

    @staticmethod
    def get_ind(x,names):
        if isinstance(x,str):
            return x
        return '_'.join([j for i,j in enumerate(x) if i in names])

    def msa2nt(self): #ilength is either fixed length, or 'real', or dict
        #convert protein msa to triplet start positions
        ntpos = (self.msa!='-').astype('int').apply(np.cumsum,1)-1
        ntpos*=3
        ntpos = ntpos.where(self.msa!='-',other=np.nan)
        ntpos = ntpos.reset_index().melt(id_vars='index',var_name='msacol',value_name='ntpos')
        ntpos = ntpos[ntpos.ntpos.notna()]
        ntpos.ntpos = ntpos.ntpos.astype('int')
#!!!!        
        #create exon table with  exon lengths and starts
        elen = {i:[len(k) for k in j] for i,j in self.exons.items()}
        m = max([len(i) for i in elen.values()])
        elen = pd.DataFrame({i:j+[np.nan]*(m-len(j)) for i,j in elen.items()})
        #elen = pd.DataFrame(self.exons).applymap(len)
        ecumlen = elen.apply(np.cumsum)
        ecumlen -= elen #starting positions of exons
        ecumlen = ecumlen.transpose().reset_index().melt(id_vars='index',
                                                         var_name='exon_number',value_name='exonstart')
        ecumlen = ecumlen[ecumlen.exonstart.notna()]
        ecumlen.exonstart = ecumlen.exonstart.astype('int')
        
        elen = elen.transpose().reset_index().melt(id_vars='index',
                                                   var_name='exon_number',value_name='exonlength')
        #for each triplet select exon(s) it belongs to
        m = ecumlen.merge(ntpos)
        m['delta'] = m.ntpos-m.exonstart
        m = m[m.delta>=0].sort_values('delta').drop_duplicates(['index','ntpos']).sort_values(['index','ntpos'])
        if any(m.groupby(['index','ntpos']).size()!=1):
            print('smth wrong with filtration')
    
        #convert coordinates to triplets
        m = m.merge(elen)
        m['exonend'] = m.exonlength+m.exonstart
        m['nexte'] = (m.ntpos+3-m.exonlength-m.exonstart).astype('int')
        
        sequences = {i:''.join(j) for i,j in self.exons.items()}
        def get_triplet(row,sequences):
            t = sequences[row['index']][row.ntpos:row.ntpos+3]
            if row.nexte>=0:
                x = 3-row.nexte
                t = t[:x]+'~'+t[x:]
            return t
        m['triplet'] = m.apply(get_triplet,args=(sequences,),axis=1)
    
        #remove introns at the end of cds
        ind = m.groupby('index').tail(1).index
        m.loc[ind,'triplet'] = m.loc[ind,'triplet'].apply(lambda x: x[:-1])
        
        aln = m.pivot(index='index',columns='msacol',values='triplet').fillna('-')
    
        #add special characters for intron gaps
        def intronpos(col):
            def _position(x):
                for i,s in enumerate(x):
                    if s=='~':
                        return i
                return -1
            positions = col.apply(_position)
            triplets = col.tolist()
            for p1 in set(positions)-{-1}:
                for j,(triplet,p2) in enumerate(zip(triplets,positions)):
                    nt = triplet
                    if p1!=p2:
                        s=0
                        for i,l in enumerate(triplet):
                            if l.isalpha():
                                s+=1
                            if s==p1:
                                nt = nt[:i+1]+['#']+nt[i+1:]
                                break
                    triplets[j] = nt
            l = max([len(i) for i in triplets])
            return [l*'-' if i[0]=='-' else ''.join(i) for i in triplets ]
        aln = aln.applymap(list).apply(intronpos)
    
        #expand msa score to triplets
        newscore = []
        for i,j in zip(self.msascore,aln.iloc[0].apply(len)):
            newscore+=[i]*j
    
        #convert nt alignment to coordinates of nts
        #ind = [Aln.get_ind(i,names) for i in aln.index]
        ind = aln.index.tolist()
        aln = pd.DataFrame(aln.apply(lambda x: ''.join(x),1).apply(list).tolist(),index=ind)
        try:
            aln.loc['score'] = newscore
        except Exception as e:
            print(e)
            return aln,newscore
        aln = aln.transpose()#.reset_index()
        cond = (aln[ind]=='~').apply(any,1)
        aln.loc[cond,'score'] = np.nan
        aln[ind] = aln[ind].applymap(lambda x: x.upper())
        self.ntmsa = aln

    def get_ntmapping(self,ilength=100,setvals=True): #ilength is either fixed length, or 'real', or dict
        aln = self.ntmsa.copy()
        first = self.ntmsa.head(1).applymap(lambda x: '~' if isinstance(x,str) else np.nan)
        aln = pd.concat([first,aln])
        ind = aln.drop('score',1).columns.tolist()
        if isinstance(ilength,(int,float)):
            aln = aln.replace('~',ilength)
            aln.iloc[0,0:aln.shape[1]-1] = 0
        else:
            if ilength=='real':
                ilength = {i:[0]+[len(k) for k in j] for i,j in self.introns.items()}
            for col in ind:
                aln.loc[aln[col]=='~',col] = ilength[col]            
        d = {'A':1,'T':1,'G':1,'C':1,'-':0,'#':0}
        aln.replace(d,inplace=True)
        aln[ind] = aln[ind].apply(np.cumsum) - aln[ind]

        mask = self.ntmsa=='-'
        aln = aln.where(~mask, other=np.nan)
        if setvals:
            self.ntmapping = aln

        #construct gtf
        elen = {i:[len(k) for k in j] for i,j in self.exons.items()}
        m = max([len(i) for i in elen.values()])
        gtf = pd.DataFrame({i:j+[np.nan]*(m-len(j)) for i,j in elen.items()})
        cols = [i for i in gtf.columns]
        if isinstance(ilength,(int,float)):
            gtf['intron'] = ilength
            starts = gtf.apply(np.cumsum)-gtf
            starts = starts[cols].add(starts.intron,axis=0)
        else:
            m = max([len(i) for i in ilength.values()])
            ilength = pd.DataFrame({i:j+[0]*(m-len(j)) for i,j in ilength.items()})
            ilength = ilength.apply(np.cumsum)
            starts = (gtf[cols].apply(np.cumsum)-gtf+ilength)[cols]
            
        ends = starts+gtf[cols]
        starts = starts.reset_index().melt(id_vars='index',var_name='sequence',value_name='start')
        ends = ends.reset_index().melt(id_vars='index',var_name='sequence',value_name='end')
        gtf = starts.merge(ends)
        if setvals:
            self.gtf = gtf
        return aln,gtf

    def plot_ntmsa(self,width=0.2,scorethr=-np.inf,cmap='vlag',yticks=None,Z=None,
                   subplot_kwargs=dict(figsize=(10,5),width_ratios=[19,1],constrained_layout=True)):
        if Z is None:
            f,(ax,cax) = plt.subplots(1,2,**subplot_kwargs)
        else:
            if len(subplot_kwargs['width_ratios'])==2:
                x = subplot_kwargs['width_ratios']
                subplot_kwargs['width_ratios'] = [sum(x)/5]+x
            f,(dax,ax,cax) = plt.subplots(1,3,**subplot_kwargs)
            #ax.sharey(dax)
            dn = dendrogram(Z,ax = dax,orientation='left')
            dax.yaxis.set_label_position("left")
            dax.yaxis.tick_left()
            l = [i[1] for i in sorted(yticks.items())]
            dax.set_yticks(dax.get_yticks(),labels=l)
            dax.invert_yaxis()

        if yticks is None:
            yticks = dict()
            for i,(key,df) in enumerate(self.gtf.groupby('sequence')):
                ax.plot([min(df.start),max(df.end)],[i,i],color='black',zorder=-1)
                for _,row in df.iterrows():
                    ax.fill_between([row.start,row.end],[i-width,i-width],[i+width,i+width],color='black',zorder=5)
                yticks[i] = key
        else:
            inv = {j:i for i,j in yticks.items()}
            for key,df in self.gtf.groupby('sequence'):
                i = inv[key]
                ax.plot([min(df.start),max(df.end)],[i,i],color='black',zorder=-1)
                for _,row in df.iterrows():
                    ax.fill_between([row.start,row.end],[i-width,i-width],[i+width,i+width],color='black',zorder=5)
            
            
        t = list(yticks.keys())
        l = list(yticks.values())
        ax.set_yticks(t,labels=l)
        if Z is not None:
            ax.set_yticks([])
        t = sorted(t)
        vmin,vmax = self.ntmapping.score.min(),self.ntmapping.score.max()
        if vmin>=0:
            norm = mpl.colors.Normalize(-vmax,vmax)
        elif vmax<=0:
            norm = mpl.colors.Normalize(vmin,-vmin)
        else:
            norm = mpl.colors.TwoSlopeNorm(0,vmin,vmax)
        cmap = mpl.cm.get_cmap(cmap)
        cons = self.ntmapping[self.ntmapping.score>=scorethr]
        for _,row in cons.iterrows():
            c = cmap(norm(row.score))
            for i in t[:-1]:
                col1 = yticks[i]
                col2 = yticks[i+1]
                x1 = row[col1]
                x2 = row[col2]
                ax.fill_betweenx([i+width,i+1-width],[x1,x2],[x1+1,x2+1],color=c)
        mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm)
        cax.set_title('mean\nBLOSUM62')
        ax.yaxis.set_inverted(True)
        #ax.set_xticks([])
        return f

    def msa2fa(self):
        fa = []
        for i,row in self.msa.apply(lambda x: ''.join(x),1).items():
            fa.append('>'+i)
            fa.append(row)
        return '\n'.join(fa)

    def msa2order(self,ax=None):
        if ax is None:
            f,ax = plt.subplots()
        fa = self.msa2fa()
        aln = AlignIO.read(StringIO(fa), 'fasta')
        dm = DistanceCalculator('blosum62').get_distance(aln)
        dist = [i for item in dm.matrix for i in item[:-1]]
        Z = linkage(dist)
        dn = dendrogram(Z,ax = ax,orientation='left')
        #ind = [Aln.get_ind(i,names) for i in self.msa.index]
        ind = [i for i in self.msa.index]
        order = dn['leaves']
        ticks =  {i:j for i,j in zip(order,ind)}
        l = [i[1] for i in sorted(ticks.items())]
        ax.yaxis.set_label_position("left")
        ax.yaxis.tick_left()
        ax.set_yticks(ax.get_yticks(),labels=l)
        ax.invert_yaxis()
        plt.close()
        return ticks,Z,f

    @staticmethod
    def _exonnum(lst,col):
        borders = np.cumsum([len(i) for i in lst])
        res = []
        curr = 1
        for elem in col:
            if elem>borders[curr-1]:
                curr+=1
            res.append(curr)
        return pd.Series(res,index=col.index)
        
    def nt2exon(fam):
        df = fam.ntmsa.copy()
        df = df[df.score.notna()]
        mask = df=='-'
        score = df.score
        df = (df!='-').astype(int).apply(np.cumsum)
        df.score = score
        for col in df.columns:
            if col!='score':
                df[col] = Aln._exonnum(fam.exons[col],df[col])
        df = df.where(~mask,other=np.nan)
        return df

    def coord(self,seqname,x):
        return Coord(self,seqname,x)



class Node():
    def __init__(self,seq,num,length,x,y):
        self.seq = seq
        self.num = num
        self.length = length
        self.x = x
        self.y = y
        self.name = f'{seq}_{num}'
    def __str__(self):
        return str(self.__dict__)
    def __repr__(self):
        return 'Node: '+str(self.__dict__)

class FDgraph():
    def __init__(self,nodes,edges,k,neighbors=None,scorethr=1):
        self.nodes = nodes #dict(name:Node)
        self.edges = edges # dict with keys (name1,name2)
        self.k = k
        self.scorethr = scorethr
        if neighbors is None:
            neighbors = 0.7 * np.median(list(edges.values()))
        self.neighbors = neighbors
    @classmethod
    def from_aln(cls,fam,ilength=200,scorethr=1):
        df = fam.nt2exon()
        df = df[df.score>scorethr]
        cols = df.drop('score',1).columns
        res = []
        for col1,col2 in combinations(cols,2):
            n = df.groupby([col1,col2]).score.agg(sum)
            n = n.reset_index()
            n[col1] = col1+"_"+n[col1].astype(int).astype(str)
            n[col2] = col2+"_"+n[col2].astype(int).astype(str)
            n = n.rename(columns={col1:'node1',col2:'node2'})
            res.append(n)
            res.append(n.rename(columns={'node1':'node2','node2':'node1'}))
        edges = pd.concat(res).set_index(['node1','node2']).score.to_dict()
        nodes = dict()
        for y,(seq,val) in enumerate(fam.exons.items()):
            cumlen = 0
            for i,exon in enumerate(val):
                num = i+1
                length = len(exon)
                x = cumlen+length//2
                cumlen+= length+ilength
                node = Node(seq,num,length,x,y*ilength)
                nodes[node.name] = node
        return FDgraph(nodes,edges,ilength, scorethr=scorethr)

    @staticmethod
    def get_dx(n1,n2):
        delta = n1.x - n2.x
        sgn = 0 if delta==0 else delta/abs(delta)
        delta = abs(delta) - abs(n1.length+n2.length)/2
        if delta<0:
            delta = 1
        if np.isnan(delta):
            print(n1.name,n2.name,'delta')
        return delta*sgn,sgn   

#    def repulsion(self,n1,n2):
#        n1 = self.nodes[n1]
#        n2 = self.nodes[n2]
#        if n1.seq != n2.seq:
#            return 0
#        dx,sgn = FDgraph.get_dx(n1,n2)
#        return -sgn*self.k**2/dx**2

    def attraction(self,n1,n2):
        if (n1,n2) in self.edges.keys():
            score = self.edges[(n1,n2)]
        else:
            score = 0
        n1 = self.nodes[n1]
        n2 = self.nodes[n2]
        if n1.seq == n2.seq:
            return 0
        dx,sgn = FDgraph.get_dx(n1,n2)
        return score*dx/self.k

    def repulsion(self,n1,n2):
        n1 = self.nodes[n1]
        n2 = self.nodes[n2]
        if (n1.seq!=n2.seq) or (abs(n1.num-n2.num)!=1):
            return 0
        dx,sgn = FDgraph.get_dx(n1,n2)
        delta = self.k - abs(dx)
        sgn2 = 0 if delta==0 else delta/abs(delta)
        val = sgn*sgn2*delta**2/self.k
        return -val

    def move(self,t,repcoef,debug=False):
        for n2 in self.nodes:
            F = 0
            for n1 in self.nodes:
                if n1!=n2:
                    f1,f2 = self.repulsion(n1,n2),self.attraction(n1,n2)
#                    if (f1>1000) or (f2>1000):
#                        print(n2,n1,f1,f2)
#                    if np.isnan(f1):
#                        print(n1,n2,'repulsion')
#                    if np.isnan(f2):
#                        print(n1,n2,'attraction')
                    f = f1*repcoef+f2
                    if not np.isnan(f):
                        F += f*t
            #calculate borders
            node = self.nodes[n2]
            if node.num==1:
                lb = 0
            else:
                lkey = node.seq+'_'+str(node.num-1)
                lnode = self.nodes[lkey]
                lb = lnode.x+lnode.length//2+50
            rkey = node.seq+'_'+str(node.num+1)
            if rkey in self.nodes.keys():
                rnode = self.nodes[rkey]
                rb = rnode.x-rnode.length//2-10
            else:
                rb = lnode.x+10000
            moved = node.x+F
            pos = min(max(moved,lb),rb)
#            if F>self.k:
#                print('move',n2,F,pos-self.nodes[n2].x)
            if debug:
                print('move',n2,F,pos-self.nodes[n2].x)
            self.nodes[n2].x = pos

    @staticmethod
    def exp_t(t,iterations,a):
        ymin = t/iterations
        xmin = (-(np.log(ymin/t)))**(1/a)
        x = np.linspace(0,xmin,iterations)
        y = t*np.exp(-(x**a))
        return y
    
    def FD(self,iterations=50,t=None,repcoef=1,a=1):
        if t is None:
            t = self.k*0.1
        tarr = FDgraph.exp_t(t,iterations,a)
        for t in tarr:
            self.move(t,repcoef)

    def to_ilength(self,minlen=20):
        ilen = defaultdict(list)
        prev = dict()
        cum = dict()
        for node in self.nodes.values():
            if node.num==1:
                ilen[node.seq].append(int(node.x-(node.length/2)))
                prev[node.seq] = None
                cum[node.seq] = 0
        for node in self.nodes.values():
            if prev[node.seq] is not None:
                intron = int(node.x-(node.length)/2) - prev[node.seq]
                if intron<minlen:
                    cum[node.seq]+= minlen-intron
                ilen[node.seq].append(max(minlen,intron))
            prev[node.seq] = int(node.x+(node.length)/2+cum[node.seq])
        mini = min([i[0] for i in ilen.values()])
        for key in ilen.keys():
            ilen[key][0]-=mini
        return ilen


class Coord():
#genome coordinates are self-explainable
#gene coordinates start in ATG and assume real intron length
#fragment coordinates are in the form of (exon/intron, number, nt from start)
#relfrag is the same except the last term is nt from start relative to fragment length
#ei coordinates are superset of gene coordinates with arbitrary intron lengths
    def __init__(self,aln,seqname,x):
        self.aln = aln
        self.seqname = seqname
        self.x = x
    def gene2genome(self):
        x = self.x
        seqname = self.seqname
        strand,start = self.aln.sequences[seqname]
        coord = x-start
        if strand=='+':
            self.x = start+x
            return self
        self.x = start-x
        return self
    def genome2gene(self):
        x = self.x
        seqname = self.seqname
        strand,start = self.aln.sequences[seqname]
        if strand=='+':
            self.x = x-start
            return self
        self.x = start-x
        return self

    def _genefrag(self,ilength='real'):
        seqname = self.seqname
        exon = [len(i) for i in self.aln.exons[seqname]]
        if ilength=='real':
            intron = [len(i) for i in self.aln.introns[seqname]]+[0]
            start = 0
        else:
            intron = ilength[seqname][1:]+[0]
            start = ilength[seqname][0]
        gtf = []
        for i,ex in enumerate(exon):
            gtf.append([start,ex+start])
            start+= (ex+intron[i])
        return pd.DataFrame(gtf,columns=['start','end'])
       
    def ei2fragment(self,ilength='real'):
        x = self.x
        seqname = self.seqname
        gtf = self._genefrag(ilength=ilength)
        ex = gtf[(gtf.start<=x)&(gtf.end>=x)]
        if ex.shape[0]==1:
            row = ex.iloc[0]
            self.x = ('exon',row.name,x-row.start)
            return self
        ii = gtf[gtf.end<x]
        if ii.shape[0]==0:
            raise ValueError(f'{x} is less than start of cds {gtf.start.iloc[0]}')
        if ii.iloc[-1].name==gtf.iloc[-1].name:
            raise ValueError(f'{x} is bigger than end of cds {gtf.end.iloc[-1]}')
        self.x = ('intron',ii.iloc[-1].name,x-ii.iloc[-1]['end'])
        return self
    def fragment2ei(self,ilength='real'):
        x = self.x
        seqname = self.seqname
        gtf = self._genefrag(ilength=ilength)
        if x[0]=='exon':
            val = gtf.loc[x[1],'start']+x[2]
            if val > gtf.loc[x[1],'end']:
                raise ValueError(f'Fragment coordinates {x} are invalid')
            self.x = val
            return self
        val = gtf.loc[x[1],'end']+x[2]
        if (x[1] == gtf.iloc[-1].name):
            raise ValueError(f'Fragment coordinates {x} are invalid')
        if val >= gtf.loc[x[1]+1,'start']:
            raise ValueError(f'Fragment coordinates {x} are invalid')
        self.x = val
        return self
    def cds2fragment(self):
        x = self.x
        seqname = self.seqname
        start = 0
        for i,ex in enumerate(self.aln.exons[seqname]):
            if x <= start+len(ex):
                self.x = ('exon',i,x-start)
                return self
            start+=len(ex)
        raise ValueError(f'CDS coordinate {x} is bigger than CDS length {start}')
    def fragment2cds(self):
        x = self.x
        seqname = self.seqname
        if x[0]!='exon':
            raise ValueError(f'Fragment coordinates {x} are invalid')
        l = [len(i) for i in self.aln.exons[seqname]]
        if x[1]>=len(l):
            raise ValueError(f'Fragment coordinates {x} are invalid')
        if x[2]>l[x[1]]:
            raise ValueError(f'Fragment coordinates {x} are invalid')
        self.x = sum(l[:x[1]])+x[2]
        return self

    def frag2relfrag(self,ilength='real'):
        x = self.x
        seqname = self.seqname
        if x[0]=='exon':
            l = len(self.aln.exons[seqname][x[1]])
        elif ilength=='real':
            l = len(self.aln.introns[seqname][x[1]])
        else:
            l = ilength[seqname][x[1]+1]
        self.x = (x[0],x[1],x[2]/l)
        return self
    
    def relfrag2frag(self,ilength='real'):
        x = self.x
        seqname = self.seqname
        if x[0]=='exon':
            l = len(self.aln.exons[seqname][x[1]])
        elif ilength=='real':
            l = len(self.aln.introns[seqname][x[1]])
        else:
            l = ilength[seqname][x[1]+1]
        self.x = (x[0],x[1],l*x[2])
        return self


def plot_rectangle(ax,x1,x2,y,width=0.1,color='black',alpha=1,zorder=1):
    ax.fill_between([x1,x2],[y-width,y-width],[y+width,y+width],color=color,alpha=alpha,zorder=zorder)

def unite_exons(x):
    gtf = x.sort_values(['start','end']).drop_duplicates(['start','end'])
    pr = gtf.end.tolist()[:-1]
    pr = [pr[0]]+pr
    gtf['prevend'] = pr
    gtf['group'] = np.cumsum(gtf.start>gtf.prevend)
    return gtf.groupby('group').agg({'start':min,'end':max})

def genome2plot(clk,seqname,x,ilength):
    co = clk.coord(seqname,x).genome2gene()
    genelen = sum([len(i) for i in clk.exons[seqname]])+sum([len(i) for i in clk.introns[seqname]])
    if (co.x<0):
        return co.x+ilength[seqname][0]
    if (co.x>genelen):
        delta = co.x-genelen
        return sum([len(i) for i in clk.exons[seqname]])+sum(ilength[seqname])+delta
    co = co.ei2fragment(ilength='real')
    if co.x[0]=='exon':
        return co.fragment2ei(ilength=ilength).x
    return co.frag2relfrag(ilength='real').relfrag2frag(ilength=ilength).fragment2ei(ilength=ilength).x


