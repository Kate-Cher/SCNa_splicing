import os
import subprocess
import tempfile

import biotite.sequence
import pandas as pd
import numpy as np
import requests
from pygenomeviz import GenomeViz
from pygenomeviz.utils import ColorCycler

pd.options.mode.chained_assignment = None


def get_genes_seq(genes_dict):
    """
    Fetches the full nucleotide sequence for each gene ID from the Ensembl REST API.

    Parameters:
        genes_dict (dict): Dictionary where keys are gene names/aliases and values are Ensembl stable IDs.

    Returns:
        dict: A dictionary where keys are gene names/aliases and values are the fetched nucleotide sequences (str),
              or None if fetching failed for a specific gene.
    """
    sequence_dict = {}
    base_url = "https://rest.ensembl.org"
    for key, gene_id in genes_dict.items():
        endpoint = f"/sequence/id/{gene_id}?content-type=text/plain"
        response = requests.get(base_url + endpoint)
        if response.status_code == 200:
            sequence_dict[key] = response.text
        else:
            sequence_dict[key] = None  # Handle cases where the gene ID is not found
            print(f"Failed to fetch sequence for {gene_id}: {response.status_code}")
    return sequence_dict


def run_tblastn(protein_sequence, nucleotide_seq, evalue=0.005, match_thrashold=30):
    """
    Run tBLASTn using a protein sequence (query) against a nucleotide sequence (subject).
    Filters hits by alignment length (must be > half the query length) and match percentage.

    Parameters:
        protein_sequence (str): The protein sequence to use as the query.
        nucleotide_seq (str): The nucleotide sequence to use as the subject.
        evalue (float): E-value threshold for the BLAST search (default: 0.005).
        match_thrashold (int): Minimum percent of perfect matches to keep a hit (default: 30).

    Returns:
        tuple: A tuple containing three lists:
            - hit_positions (list): List of tuples (start, end) for each hit in the subject.
            - e_values (list): List of E-values for each hit.
            - match_percs (list): List of match percentages for each hit.
    """
    # Calculate half the length of the protein sequence for filtering
    half_protein_length = len(protein_sequence) / 2
    outfmt = 6  # Tabular output format

    # Create temporary files for the query and subject sequences
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as protein_file, \
            tempfile.NamedTemporaryFile(mode="w", delete=False) as nucleotide_file:

        # Write the protein sequence to the temporary file
        protein_file.write(f">protein_query\n{protein_sequence}\n")

        # Write the nucleotide sequences to the temporary file
        nucleotide_file.write(f">nucl_seq\n{nucleotide_seq}\n")

        # Get the paths to the temporary files
        protein_file_path = protein_file.name
        nucleotide_file_path = nucleotide_file.name

    # Define the tBLASTn command
    command = [
        "tblastn",
        "-query", protein_file_path,  # Path to the protein query file
        "-subject", nucleotide_file_path,  # Path to the nucleotide subject file
        "-evalue", str(evalue),  # E-value threshold
        "-outfmt", str(outfmt),  # Output format (6 for tabular)
        #"-word_size", str(2)
    ]

    # Run the command
    result = subprocess.run(command, capture_output=True, text=True)

    # Clean up temporary files
    os.unlink(protein_file_path)
    os.unlink(nucleotide_file_path)

    # Check if the command was successful
    if result.returncode != 0:
        raise RuntimeError(f"tBLASTn failed with error:\n{result.stderr}")

    # Parse the tabular output (format 6)
    hit_positions = []  # List to store (start, end) tuples
    e_values = []  # List to store E-values
    match_percs = []

    for line in result.stdout.strip().split("\n"):
        if line:  # Skip empty lines
            fields = line.split("\t")
            alignment_length = int(fields[3])  # Alignment length (column 4)
            s_start = int(fields[8])  # Start position of the hit in the subject
            s_end = int(fields[9])  # End position of the hit in the subject
            evalue = float(fields[10])  # E-value of the hit
            match_perc = float(fields[2])  # Percentage of identical matches

            # Filter hits by length, match percentage, and forward strand check (s_start <= s_end implies + strand or no strand info)
            if (alignment_length > half_protein_length) and (match_perc > match_thrashold) and (s_start <= s_end):
                hit_positions.append((s_start, s_end))
                e_values.append(evalue)
                match_percs.append(match_perc)

    return hit_positions, e_values, match_percs


def blast_exon_table(exon_coords, seq, evalue, match_thrashold):
    """
    Performs tBLASTn for each protein sequence (derived from exons) in a DataFrame
    against a target nucleotide sequence.

    Parameters:
        exon_coords (pd.DataFrame): DataFrame containing exon coordinates and protein sequences.
        seq (str): The target nucleotide sequence (subject) for BLAST.
        evalue (float): E-value threshold for BLAST.
        match_thrashold (int): Match percentage threshold for BLAST.

    Returns:
        pd.DataFrame: The original DataFrame updated with 'pos', 'eval', and 'match_perc'
                      columns containing BLAST results.
    """
    exon_coords = exon_coords.copy()
    # Initialize columns for BLAST results
    exon_coords['pos'] = ''
    exon_coords['eval'] = ''
    exon_coords['match_perc'] = ''
    for i in range(len(exon_coords)):
        # Only run BLAST if the protein sequence is long enough
        if len(exon_coords['prot_seq'][i]) > 8:
            pos, eval, match = run_tblastn(str(exon_coords['prot_seq'][i]), seq, evalue, match_thrashold)
            exon_coords['pos'][i] = pos
            exon_coords['eval'][i] = eval
            exon_coords['match_perc'][i] = match
    return exon_coords


def flatten_list(lt):
    """
    Flattens a list of lists, excluding non-list elements and NaN values.

    Parameters:
        lt (list): The list (possibly containing sublists) to flatten.

    Returns:
        list: The flattened list.
    """
    flattened_list = [
        item for sublist in lt
        for item in (sublist if isinstance(sublist, list) else [])
        if not (isinstance(sublist, float) and np.isnan(sublist))]
    return flattened_list


def merge_ranges(ranges):
    """
    Merges overlapping or adjacent coordinate ranges (start, end).

    Parameters:
        ranges (list): List of coordinate tuples [(start1, end1), (start2, end2), ...].

    Returns:
        list: List of merged coordinate tuples.
    """
    if not ranges:
        return []
    # Sort by start coordinate
    sorted_ranges = sorted(ranges, key=lambda x: x[0])
    merged_ranges = [sorted_ranges[0]]
    for current_start, current_end in sorted_ranges[1:]:
        previous_start, previous_end = merged_ranges[-1]
        # Check for overlap or adjacency (distance <= 1)
        if current_start <= previous_end + 1:
            # Merge: update the end of the previous range
            merged_ranges[-1] = (previous_start, max(previous_end, current_end))
        else:
            # No overlap, add as a new merged range
            merged_ranges.append((current_start, current_end))

    return merged_ranges


def adjust_range_distance(ranges, distance=200):
    """
    Adjusts the coordinates of ranges to enforce a minimum distance (intron length)
    between merged regions. All ranges after the first are shifted.

    Parameters:
        ranges (list): List of merged coordinate tuples.
        distance (int): The target distance (intron length) to maintain between ranges (default: 200).

    Returns:
        list: List of adjusted coordinate tuples.
    """
    if not ranges:
        return []
    adjusted_ranges = [ranges[0]]
    for i in range(1, len(ranges)):
        previous_start, previous_end = adjusted_ranges[-1]
        current_start, current_end = ranges[i]
        # Calculate the required shift
        shift = (previous_end + distance) - current_start
        adjusted_start = current_start + shift
        adjusted_end = current_end + shift
        adjusted_ranges.append((adjusted_start, adjusted_end))

    return adjusted_ranges


def map_adjusted_ranges(original_ranges, merged_ranges, adjusted_ranges):
    """
    Maps the original exon/hit coordinates to the new adjusted coordinates based on
    which merged region they belong to.

    Parameters:
        original_ranges (list): List of initial exon/hit coordinate tuples.
        merged_ranges (list): List of coordinate tuples after merging.
        adjusted_ranges (list): List of coordinate tuples after distance adjustment.

    Returns:
        dict: A dictionary mapping original (start, end) tuples to their adjusted (start, end) tuples.
    """
    adjusted_original_ranges = {}
    for original_start, original_end in original_ranges:
        for i, (merged_start, merged_end) in enumerate(merged_ranges):
            # Check if the original range falls within the current merged range
            if merged_start <= original_start <= merged_end:
                # Calculate the shift applied to the current merged region
                shift = adjusted_ranges[i][0] - merged_start
                adjusted_original_start = original_start + shift
                adjusted_original_end = original_end + shift
                adjusted_original_ranges[(original_start, original_end)] = (
                    adjusted_original_start, adjusted_original_end)
                break

    return adjusted_original_ranges


def mod_start_end(ex_t, mod_ranges_dict):
    """
    Modifies the 'start' and 'end' columns of an exon table using the mapped adjusted ranges.

    Parameters:
        ex_t (pd.DataFrame): Exon coordinate table.
        mod_ranges_dict (dict): Dictionary mapping original (start, end) to adjusted (start, end).

    Returns:
        pd.DataFrame: Exon table with modified 'start' and 'end' coordinates.
    """
    ex_t = ex_t.copy()
    # Create temporary column with (start, end) tuple for mapping
    ex_t['start_end'] = ex_t.apply(lambda x: [(x.start, x.end)], axis=1)
    # Apply the mapped ranges
    ex_t['start_end'] = ex_t['start_end'].apply(lambda x: [mod_ranges_dict[el] for el in x])
    # Update 'start' and 'end' columns
    ex_t['start'] = ex_t['start_end'].apply(lambda x: x[0][0])
    ex_t['end'] = ex_t['start_end'].apply(lambda x: x[0][1])
    return ex_t


def mod_pos(ex_t, mod_ranges_dict):
    """
    Modifies the exon hit 'pos' column (BLAST results) in a table using the mapped adjusted ranges.

    Parameters:
        ex_t (pd.DataFrame): Exon table containing BLAST results in the 'pos' column.
        mod_ranges_dict (dict): Dictionary mapping original (start, end) to adjusted (start, end).

    Returns:
        pd.DataFrame: Exon table with modified 'pos' coordinates.
    """
    ex_t = ex_t.copy()
    # Apply the mapped ranges to all hit positions in the 'pos' list
    ex_t['pos'] = ex_t['pos'].apply(lambda x: [mod_ranges_dict[el] for el in x])
    return ex_t


def modify_gene_tables(ex_ts, gene, intron_len=200):
    """
    Coordinates the merging and distance adjustment for all exon and BLAST hit coordinates
    related to a specific gene, effectively standardizing 'intron' lengths.

    Parameters:
        ex_ts (dict): Dictionary of exon tables (results of blast_exon_table).
        gene (str): The name of the gene whose coordinates are being modified.
        intron_len (int): The target intron length for visualization (default: 200).

    Returns:
        dict: The dictionary of exon tables with modified coordinates.
    """
    ex_ts = ex_ts.copy()
    # Identify keys in ex_ts that contain the gene name
    keys_to_mod = [el for el in ex_ts.keys() if gene in el]
    all_ranges = []  # List to collect all exon and BLAST hit coordinates

    for key in keys_to_mod:
        if key.startswith(gene):
            # Get exon coordinates (start, end) from the table of the current gene
            all_ranges.append(flatten_list(ex_ts[key].apply(lambda x: [(x.start, x.end)], axis=1)))
        else:
            # Get BLAST hit coordinates ('pos' column) from the comparison tables
            all_ranges.append(flatten_list(ex_ts[key]['pos']))

    all_ranges = flatten_list(all_ranges)
    merged_ranges = merge_ranges(all_ranges)
    adjusted_merged_ranges = adjust_range_distance(merged_ranges, intron_len)
    # Map the original coordinates to the new adjusted coordinates
    mapped_adj_ranges = map_adjusted_ranges(all_ranges, merged_ranges, adjusted_merged_ranges)

    # Apply the modified ranges to all relevant tables
    for key in keys_to_mod:
        if key.startswith(gene):
            # Modify start/end positions for the gene's own exons
            ex_ts[key] = mod_start_end(ex_ts[key], mapped_adj_ranges)
        else:
            # Modify BLAST hit positions ('pos' column)
            ex_ts[key] = mod_pos(ex_ts[key], mapped_adj_ranges)
    return ex_ts


def get_ex_tables_alt(genes_dict, scn_isof, n_exs=9, draw_order=[], modify_intron_len=False, evalue=0.0005,
                      match_thrashold=30, intron_len=200):
    """
    Main function to fetch gene sequences, retrieve exon tables for selected isoforms,
    perform reciprocal tBLASTn between genes, and optionally adjust 'intron' lengths.

    Parameters:
        genes_dict (dict): Dictionary of gene names/aliases and their Ensembl IDs.
        scn_isof (pd.DataFrame): DataFrame listing the selected transcript IDs for drawing.
        n_exs (int): The maximum number of N-terminal exons to retrieve for each isoform (default: 9).
        draw_order (list): The desired order of gene tracks (defaults to keys of genes_dict).
        modify_intron_len (bool): If True, coordinates are adjusted to a fixed 'intron' length.
        evalue (float): E-value threshold for BLAST.
        match_thrashold (float): Match percentage threshold for BLAST.
        intron_len (int): The target intron length if modification is enabled.

    Returns:
        dict: A dictionary of DataFrames containing exon coordinates and BLAST results
              for all gene comparisons.
    """
    if draw_order == []:
        draw_order = list(genes_dict.keys())

    genes_seq = get_genes_seq(genes_dict)
    isof_dict = {}
    # Get exon tables for selected isoforms for each gene
    for el in draw_order:
        isof_dict[el] = get_isoforms_alt(genes_dict[el], genes_seq[el], scn_isof=scn_isof, n_exs=n_exs)

    blast_res_t = {}
    # Perform reciprocal tBLASTn comparisons between adjacent genes in the draw_order
    for i in range(len(genes_dict) - 1):
        # blast res (Gene_i -> Gene_i+1)
        blast_res_t[draw_order[i] + '_' + draw_order[i + 1]] = blast_exon_table(isof_dict[draw_order[i]],
                                                                                genes_seq[draw_order[i + 1]], evalue,
                                                                                match_thrashold)
        # blast res (Gene_i+1 -> Gene_i)
        blast_res_t[draw_order[i + 1] + '_' + draw_order[i]] = blast_exon_table(isof_dict[draw_order[i + 1]],
                                                                                genes_seq[draw_order[i]], evalue,
                                                                                match_thrashold)

    if modify_intron_len:
        blast_res_t = blast_res_t.copy()
        # Apply coordinate modification for each gene
        for gene in genes_dict.keys():
            blast_res_t = modify_gene_tables(blast_res_t, gene, intron_len)

    return blast_res_t


def get_isoforms_alt(gene_id, gene_seq, scn_isof, n_exs):
    """
    Fetches transcript/exon data from Ensembl, filters for selected isoforms,
    calculates coding exon coordinates and protein sequences, and selects the
    first N coding exons.

    Parameters:
        gene_id (str): Ensembl stable ID of the gene.
        gene_seq (str): The full nucleotide sequence of the gene.
        scn_isof (pd.DataFrame): DataFrame listing the selected transcript IDs.
        n_exs (int): The maximum number of N-terminal coding exons to retrieve.

    Returns:
        pd.DataFrame: A DataFrame of the selected coding exons with coordinates and
                      protein sequences, or None if no isoforms are found or an error occurs.
    """
    # Fetch gene and transcript data with expanded structure
    url = f"https://rest.ensembl.org/lookup/id/{gene_id}?expand=1"
    response = requests.get(url, headers={"Content-Type": "application/json"})
    if response.status_code == 200:
        data = response.json()
        gene_start = data['start']
        gene_end = data['end']
        isoforms = data.get("Transcript", [])

        if isoforms:
            ex_table = pd.DataFrame()
            for isoform in isoforms:
                if 'Translation' in isoform.keys():
                    translation_start = int(isoform['Translation']['start'])
                    translation_end = int(isoform['Translation']['end'])

                    # Filter: Only process selected transcripts (isoforms)
                    if isoform['id'] in list(scn_isof['id']):

                        # Logic to calculate coding exon coordinates relative to the gene start
                        # The logic handles both forward (strand 1) and reverse (strand -1) strands
                        if isoform['strand'] == 1:
                            exs = [
                                [
                                    isoform['id'],
                                    el['seq_region_name'],
                                    # Calculate start relative to gene_start, capped by translation boundaries
                                    min(max(el['start'], translation_start), translation_end) - gene_start,
                                    # Calculate end relative to gene_start, capped by translation boundaries
                                    max(min(el['end'], translation_end), translation_start) - gene_start +
                                    (0 if min(max(el['start'], translation_start), translation_end) - gene_start == max(
                                        min(el['end'], translation_end),
                                        translation_start) - gene_start else 1),
                                    # Adjustment for half-open interval vs closed
                                    el['strand'],
                                    el['start'],
                                    el['end'],
                                    translation_start,
                                    translation_end
                                ]
                                for el in isoform['Exon']
                            ]
                        else:  # strand == -1
                            exs = [[isoform['id'],
                                    el['seq_region_name'],
                                    # Calculate start relative to gene_end, capped by translation boundaries
                                    gene_end - max(min(el['end'], translation_end), translation_start),
                                    # Calculate end relative to gene_end, capped by translation boundaries
                                    gene_end - min(max(el['start'], translation_start), translation_end) +
                                    (0 if gene_end - max(min(el['end'], translation_end),
                                                         translation_start) == gene_end - min(max(el['start'],
                                                                                                  translation_start),
                                                                                              translation_end) else 1),
                                    # Adjustment for half-open interval vs closed
                                    el['strand'],
                                    el['start'],
                                    el['end'],
                                    translation_start,
                                    translation_end] for el in isoform['Exon']]

                        # Convert to DataFrame and rename columns
                        exs = pd.DataFrame(exs).rename(columns={0: 'tr_id', 1: 'chr', 2: 'start', 3: 'end', 4: 'strand',
                                                                5: 'start_real', 6: 'end_real', 7: 'TSS', 8: 'TSE'})

                        # Extract nucleotide sequence based on calculated coordinates (start/end are 0-based in Python slicing)
                        exs['seq'] = exs.apply(lambda x: gene_seq[int(x.start): int(x.end)], axis=1)
                        exs['ex_len'] = exs['seq'].apply(lambda x: len(x))

                        # Reading frame calculation
                        exs['frame0'] = 0
                        exs['frame1'] = 0
                        exs['frame1'][0] = (exs['ex_len'][0] % 3) * (-1)  # Frame shift after the first exon

                        for i in range(1, len(exs)):
                            exs['frame0'][i] = int(exs['frame1'][i - 1] % 3)  # Starting frame for current exon
                            exs['frame1'][i] = int(
                                (exs['ex_len'][i] - exs['frame0'][i]) % 3 * (-1))  # Ending frame shift

                        # Translation function
                        def ex_translate(row):
                            # Slice the nucleotide sequence according to the frame
                            if row['frame1'] == 0:
                                return biotite.sequence.NucleotideSequence(row['seq'][row['frame0']:]).translate(
                                    complete=True)
                            else:
                                return biotite.sequence.NucleotideSequence(
                                    row['seq'][row['frame0']:row['frame1']]).translate(complete=True)

                        exs['prot_seq'] = exs.apply(ex_translate, axis=1)
                        # Remove trailing stop codon from protein sequence
                        exs['prot_seq'] = exs['prot_seq'].apply(
                            lambda x: biotite.sequence.ProteinSequence(str(x).rstrip('*')))

                        # Filter out empty sequences and select the first n_exs coding exons
                        if len(exs.loc[exs['seq'] != '']) > n_exs:
                            exs = exs.loc[exs['seq'] != ''].iloc[range(n_exs)]

                        # Only append if the protein sequence does not contain an internal stop codon
                        if not exs['prot_seq'].astype(str).str.contains(r'\*', regex=True).any():
                            ex_table = ex_table.append(pd.DataFrame(exs), ignore_index=True)

            ex_table['TSS'] = ex_table['TSS'].astype(int)
            ex_table['TSE'] = ex_table['TSE'].astype(int)
            # Final filtering: keep exons with length >= 1 and drop duplicates based on protein sequence
            ex_table = ex_table.loc[(ex_table['ex_len'] >= 1)].drop_duplicates(subset='prot_seq').reset_index(drop=True)

            return ex_table
        else:
            print('No isoforms found')
            return None
    else:
        print(f"Error fetching isoforms: {response.status_code}")
        return None


def draw_tracks(ex_ts, scale=False, color_pal=''):
    """
    Creates and draws the genome tracks (exons and connecting links) using pygenomeviz.

    Parameters:
        ex_ts (dict): Dictionary of exon tables with coordinates and BLAST results.
        scale (bool): If True, tracks are scaled by percentage (0-1000). If False, real coordinates are used.
        color_pal (dict): A dictionary mapping gene names to colors. If empty, one is generated.

    Returns:
        matplotlib.figure.Figure: The generated matplotlib figure object.
    """
    # Determine the order of tracks from the dictionary keys
    name_order = list(dict.fromkeys([el.split('_')[0] for el in ex_ts.keys()]))
    gv = GenomeViz(
        fig_width=5,  # Width of the figure
        fig_track_height=0.6,  # Height of each track
        feature_track_ratio=0.4,  # Ratio of feature track height
        track_align_type="center",  # Alignment type
    )
    loc_type = 'perc' if scale else 'real'
    if color_pal == '':
        color_pal = get_pallette(name_order)

    # Add tracks for all genes in the comparison pairs
    i = 0
    for i in range(len(name_order) - 1):
        # Add track for the first gene of the comparison pair (Gene_i)
        add_gene_track(ex_ts[name_order[i] + '_' + name_order[i + 1]], name_order[i], gv, location_type=loc_type,
                       palette=color_pal)
    # Add track for the last gene (Gene_N-1)
    add_gene_track(ex_ts[name_order[i + 1] + '_' + name_order[i]], name_order[len(name_order) - 1], gv,
                   location_type=loc_type, palette=color_pal)

    # Draw connections between adjacent tracks
    for i in range(len(name_order) - 1):
        connect_tracks(ex_ts[name_order[i] + '_' + name_order[i + 1]], ex_ts[name_order[i + 1] + '_' + name_order[i]],
                       name_order[i], name_order[i + 1], gv, location_type=loc_type, palette=color_pal)

    return gv.plotfig()


def connect_tracks(df1, df2, track1_name, track2_name, gv, location_type='real', palette=''):
    """
    Draws connecting links between two gene tracks based on the tBLASTn hit coordinates.

    Parameters:
        df1 (pd.DataFrame): Exon table for the query (e.g., Gene1->Gene2 table).
        df2 (pd.DataFrame): Exon table for the subject (e.g., Gene2->Gene1 table).
        track1_name (str): Name of the first track (Gene1).
        track2_name (str): Name of the second track (Gene2).
        gv (GenomeViz): The GenomeViz object.
        location_type (str): 'real' for absolute coordinates, 'perc' for percentage-based scaling.
        palette (dict): Color palette.
    """
    # Determine the overall start and end coordinates for each gene/track
    df1_start = min(df1['start'])
    df2_start = min(df2['start'])
    df1_end = max(df1['end'])
    df2_end = max(df2['end'])

    if location_type == 'real':
        # Draw 1-2 connections (exons in df1 to hits in df2)
        for _, row in df1.iterrows():
            for pos, match_p in zip(row.pos, row.match_perc):
                # Clamp hit positions to the boundary of the subject gene (df2)
                pos_0 = max(min(pos[0], df2_end), df2_start)
                pos_1 = max(min(pos[1], df2_end), df2_start)

                if (df2_start <= pos_0 <= df2_end):
                    # Add link: from (track1, exon_start_relative, exon_end_relative) to (track2, hit_start_relative, hit_end_relative)
                    color = palette.get(track1_name, 'green')
                    gv.add_link((track1_name, row['start'] - df1_start, row['end'] - df1_start),
                                (track2_name, pos_0 - df2_start, pos_1 - df2_start),
                                alpha=match_p / 100, color=color)

        # Draw 2-1 connections (exons in df2 to hits in df1)
        for _, row in df2.iterrows():
            for pos, match_p in zip(row.pos, row.match_perc):
                # Clamp hit positions to the boundary of the subject gene (df1)
                pos_0 = max(min(pos[0], df1_end), df1_start)
                pos_1 = max(min(pos[1], df1_end), df1_start)

                if df1_start <= pos_0 <= df1_end:
                    # Add link: from (track2, exon_start_relative, exon_end_relative) to (track1, hit_start_relative, hit_end_relative)
                    color = palette.get(track2_name, 'blue')
                    gv.add_link((track2_name, row['start'] - df2_start, row['end'] - df2_start),
                                (track1_name, max(0, pos_0 - df1_start), pos_1 - df1_start),
                                alpha=match_p / 100 * 0.8, color=color)


    else:  # location_type == 'perc' (percentage-based scaling)
        # Calculate percentage coordinates (0-1000) for exons in df1 and df2
        df1['start_perc'] = round((df1['start'] - df1_start) / (df1_end - df1_start) * 1000).astype(int)
        df1['end_perc'] = round((df1['end'] - df1_start) / (df1_end - df1_start) * 1000).astype(int)

        df2['start_perc'] = round((df2['start'] - df2_start) / (df2_end - df2_start) * 1000).astype(int)
        df2['end_perc'] = round((df2['end'] - df2_start) / (df2_end - df2_start) * 1000).astype(int)

        # Draw 1-2 connections
        for _, row in df1.iterrows():
            for pos, match_p in zip(row.pos, row.match_perc):
                # Calculate percentage coordinates for hit positions in df2
                pos_perc = list(pos)
                pos_perc[0] = int(round((pos[0] - df2_start) / (df2_end - df2_start) * 1000))
                pos_perc[1] = int(round((pos[1] - df2_start) / (df2_end - df2_start) * 1000))

                if 0 <= pos_perc[0] <= 1000:
                    color = palette.get(track1_name, 'green')
                    gv.add_link((track1_name, row['start_perc'], row['end_perc']),
                                (track2_name, pos_perc[0], pos_perc[1]),
                                alpha=0.2, color=color)

        # Draw 2-1 connections
        for _, row in df2.iterrows():
            for pos, match_p in zip(row.pos, row.match_perc):
                # Calculate percentage coordinates for hit positions in df1
                pos_perc = list(pos)
                pos_perc[0] = int(round((pos[0] - df1_start) / (df1_end - df1_start) * 1000))
                pos_perc[1] = int(round((pos[1] - df1_start) / (df1_end - df1_start) * 1000))

                if 0 <= pos_perc[0] <= 1000:
                    color = palette.get(track2_name, 'blue')
                    gv.add_link((track2_name, row['start_perc'], row['end_perc']),
                                (track1_name, max(0, pos_perc[0]), pos_perc[1]), alpha=0.2, color=color)


def add_gene_track(df1, track_name, gv, exons_to_draw='', location_type='real', alt_exs=pd.DataFrame(), palette='',
                   show_label=False):
    """
    Adds a single gene track to the GenomeViz object with its exons.

    Parameters:
        df1 (pd.DataFrame): Exon table for the gene.
        track_name (str): The name of the track/gene.
        gv (GenomeViz): The GenomeViz object.
        exons_to_draw (tuple): Range of exons to draw, e.g., (0, 9).
        location_type (str): 'real' or 'perc' for coordinate system.
        alt_exs (pd.DataFrame): Alternative exons (not used in the main flow).
        palette (dict): Color palette.
        show_label (bool): If True, labels exons (e.g., "Ex_1").
    """
    # Select a subset of exons if specified
    if exons_to_draw != '':
        df1 = df1.iloc[range(exons_to_draw[0], exons_to_draw[1])]
    df1 = df1.reset_index(drop=True)
    df1['index'] = df1.index  # Use the DataFrame index as exon numbering

    start = min(df1['start'])
    end = max(df1['end']) - start

    if location_type == 'real':
        # Add a feature track with the total length (end)
        track1 = gv.add_feature_track(track_name, end)

        # Omitted: Add alt exons if any (alt_exs logic)

        # Add main exons
        for _, row in df1.iterrows():
            label = f"Ex_{row['index'] + 1}" if show_label == True else ''
            # Calculate feature positions relative to the start of the gene track
            start_p = row['start'] - start
            end_p = row['end'] - start
            strand = row["strand"]
            color = palette.get(track_name)

            track1.add_feature(
                start_p, end_p, strand, label=label, plotstyle='bigbox', fc=color,
                text_kws=dict(rotation=45, vpos="top", hpos="center"))

    else:  # location_type == 'perc'
        # Add a feature track with a fixed length (1000 for 0-100% scale)
        track1 = gv.add_feature_track(track_name, 1000)
        # Calculate percentage coordinates
        df1['start_perc'] = round((df1['start'] - start) / (end) * 1000).astype(int)
        df1['end_perc'] = round((df1['end'] - start) / (end) * 1000).astype(int)

        # Omitted: Add alt exons if any (alt_exs logic)

        # Add main exons
        for _, row in df1.iterrows():
            label = f"Ex_{row['index'] + 1}" if show_label == True else ''
            start_p = row['start_perc']
            end_p = row['end_perc']
            strand = row["strand"]
            color = palette.get(track_name)

            if (0 <= start_p <= 1000) and (0 <= end_p <= 1000):
                track1.add_feature(
                    start_p, end_p, strand, label=label, plotstyle='bigbox', fc=color,
                    text_kws=dict(rotation=45, vpos="top", hpos="center"), alpha=0.5)


def get_pallette(gene_list):
    """
    Generates a color palette for the genes using pygenomeviz's ColorCycler.

    Parameters:
        gene_list (list): List of gene names.

    Returns:
        dict: A dictionary mapping gene names to colors.
    """
    ColorCycler.set_cmap("Set3")
    color_dict = {}
    # Get a list of distinct colors and reverse it
    color_list = ColorCycler.get_color_list(len(gene_list))[::-1]

    # Map genes to colors
    i = 0
    for el in gene_list:
        color_dict[el] = color_list[i]
        i += 1
    return color_dict


# -----------------------------------------------------------------------------
# Utility functions for final results processing
# -----------------------------------------------------------------------------

def return_duplicated(ex_ts):
    """
    Identifies and returns exons that had multiple tBLASTn hits in any of the subject genes.

    Parameters:
        ex_ts (dict): Dictionary of exon tables with BLAST results.

    Returns:
        pd.DataFrame: A DataFrame of exons with multiple hits, cleaned and deduplicated.
    """
    dupl_exs = []
    for key in ex_ts.keys():
        # Filter for exons where the 'pos' list (BLAST hits) has more than one entry
        dupl_exs.append(ex_ts[key].loc[ex_ts[key]['pos'].apply(lambda x: len(x)) > 1])

    dupl_exs = pd.concat(dupl_exs).loc[:,
               ['tr_id', 'chr', 'start_real', 'end_real', 'strand', 'seq', 'prot_seq', 'eval', 'match_perc']]
    dupl_exs['chr'] = 'chr' + dupl_exs['chr']
    # Deduplicate based on sequence and real start coordinate
    return dupl_exs.drop_duplicates(subset=['seq', 'start_real'])


def parse_input(df):
    """
    Parses the input DataFrame (from a tab-separated file) into a dictionary
    mapping the first column (gene name) to the second column (Ensembl ID).

    Parameters:
        df (pd.DataFrame): The input DataFrame (assumes two columns, no header).

    Returns:
        dict: A dictionary of gene names and Ensembl IDs.
    """
    # Sets the first column (index 0) as the index, selects the second column (index 1), and converts to dictionary
    return df.set_index([0])[1].to_dict()


def main():
    """
    Main execution function: parses arguments, processes data, and generates the output plot/data.
    """
    import argparse
    parser = argparse.ArgumentParser(description="Draw gene tracks from Ensembl data.")
    parser.add_argument("input_file", help="Input CSV file with gene IDs.")
    parser.add_argument("--scale", action="store_true", help="Use percentage-based scaling.")
    parser.add_argument("--modify_intron", action="store_true", help="Modify intron length.")
    parser.add_argument("--intron_len", type=int, default=200,
                        help="Intron length to use if --modify_intron is set.")
    parser.add_argument("--evalue", type=float, default=0.005, help="E-value threshold for BLAST.")
    parser.add_argument("--match_thrashold", type=float, default=30, help="Match percentage threshold for BLAST.")
    parser.add_argument("--save_dupl", type=str, help="Save the duplicated exons DataFrame to a file.")
    parser.add_argument("--save_plot", type=str, help="Save the plot to a file.")
    args = parser.parse_args()

    # Read input file (assumes tab-separated, no header, GeneName \t EnsemblID)
    df = pd.read_csv(args.input_file, sep='\t', header=None)
    tpm_dict = parse_input(df)

    # Dummy DataFrame for selected transcripts - this is likely a placeholder in the original code
    # as the selection of transcripts for drawing is hardcoded in get_isoforms_alt (scn_isof['id'])
    # For a proper run, scn_isof should be loaded from a file or computed.
    scn_isof = pd.DataFrame({'id': [id for id in tpm_dict.values()]})

    # Process data and perform BLAST
    br = get_ex_tables_alt(tpm_dict, scn_isof, modify_intron_len=args.modify_intron, intron_len=args.intron_len,
                           evalue=args.evalue, match_thrashold=args.match_thrashold)

    if args.save_dupl:
        dupl = return_duplicated(br)
        dupl.to_csv(args.save_dupl, sep='\t', index=False)
        print(f"Duplicated exons saved to {args.save_dupl}")

    # Generate and save plot
    fig = draw_tracks(br, scale=args.scale)
    if args.save_plot:
        fig.savefig(args.save_plot)
        print(f"Plot saved to {args.save_plot}")


if __name__ == "__main__":
    main()