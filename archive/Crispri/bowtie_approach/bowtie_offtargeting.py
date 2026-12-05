#!/usr/bin/env python3
"""
Fast off-target computation using Bowtie
Run this ONCE to generate off-target features, then use with main MERF script
"""

import pandas as pd
import subprocess
import os
import tempfile
from collections import defaultdict
import argparse

def create_guide_fasta(df, output_fasta):
    """Create FASTA file from guide sequences with position info"""
    with open(output_fasta, 'w') as f:
        for idx in df.index:
            guide_seq = df.loc[idx, 'sequence']
            genome_pos_5 = df.loc[idx, 'genome_pos_5_end']
            genome_pos_3 = df.loc[idx, 'genome_pos_3_end']
            # Use first 20nt as guide sequence
            guide_20nt = guide_seq[:20] if len(guide_seq) >= 20 else guide_seq
            # Include position info in the ID to identify on-target
            f.write(f">guide_{idx}|{guide_seq}|{genome_pos_5}|{genome_pos_3}\n")
            f.write(f"{guide_20nt}\n")
    print(f"Created FASTA with {len(df)} guides")

def run_bowtie(genome_index, guide_fasta, mismatches, output_sam):
    """Run Bowtie alignment"""
    cmd = [
        'bowtie',
        '-v', str(mismatches),  # Allow N mismatches
        '-a',  # Report all alignments
        '-f',  # Input is FASTA
        '-S',  # Output SAM format
        genome_index,
        guide_fasta,
        output_sam
    ]
    # NOTE: Removed --best and --strata flags so we get ALL alignments up to N mismatches,
    # not just the best stratum
    
    print(f"Running Bowtie with {mismatches} mismatches...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"Bowtie completed: {output_sam}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Bowtie error: {e.stderr}")
        return False

def parse_sam_file(sam_file, debug=False):
    """
    Parse SAM file and count alignments per guide
    Returns dict: guide_id -> list of (position, strand) tuples
    """
    guide_alignments = defaultdict(list)
    line_count = 0
    header_count = 0
    
    with open(sam_file, 'r') as f:
        for line in f:
            line_count += 1
            if line.startswith('@'):  # Skip header
                header_count += 1
                continue
            
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            fields = line.split('\t')
            if len(fields) < 4:
                continue
            
            guide_id = fields[0]  # guide_idx|sequence|pos5|pos3
            
            # Check if this is standard SAM format (has numeric flag)
            try:
                flag = int(fields[1])
                # Skip unmapped reads
                if flag & 4:
                    continue
                position = int(fields[3])  # 1-based position in SAM
                strand = '-' if (flag & 16) else '+'
            except ValueError:
                # This is Bowtie's compact format: guide_id strand ref_name position
                if len(fields) < 4:
                    continue
                if fields[1] not in ['+', '-']:  # Valid strand
                    continue
                strand = fields[1]
                try:
                    position = int(fields[3])
                except ValueError:
                    continue
            
            # Store alignment position and strand
            guide_alignments[guide_id].append((position, strand))
            
            if debug and len(guide_alignments) < 5:
                print(f"  Parsed: {guide_id[:50]}... -> pos={position}, strand={strand}")
    
    if debug:
        print(f"SAM file: {line_count} total lines, {header_count} header lines")
        print(f"Found alignments for {len(guide_alignments)} guides")
        if guide_alignments:
            first_guide = list(guide_alignments.keys())[0]
            print(f"Sample guide: {first_guide[:80]}...")
            print(f"  Alignments: {guide_alignments[first_guide][:5]}")
    
    return guide_alignments

def is_offtarget(alignment_pos, target_pos_5, target_pos_3, margin=5):
    """
    Determine if an alignment is an off-target
    Returns True if the alignment is NOT at the intended on-target location
    
    alignment_pos: 1-based position from SAM file (start of alignment)
    target_pos_5/3: 1-based positions from the guide metadata
    margin: nucleotides of tolerance
    """
    # Get the range of the target region
    target_start = min(target_pos_5, target_pos_3)
    target_end = max(target_pos_5, target_pos_3)
    
    # Check if alignment overlaps with target region (with margin)
    # The alignment starts at alignment_pos and extends ~20nt
    alignment_end = alignment_pos + 19  # 20nt guide
    
    # Check for overlap
    if (alignment_end >= target_start - margin and 
        alignment_pos <= target_end + margin):
        return False  # This is on-target
    
    return True  # This is off-target

def compute_offtarget_features_bowtie(genome_fasta, genome_index_base, df, output_csv, debug=False):
    """
    Main function to compute off-target features using Bowtie
    
    Parameters:
    - genome_fasta: path to E. coli genome FASTA
    - genome_index_base: base name for Bowtie index (will be created if doesn't exist)
    - df: pandas DataFrame with 'sequence' column
    - output_csv: output file path
    - debug: print debug information
    """
    
    # Step 1: Build Bowtie index if it doesn't exist
    if not os.path.exists(f"{genome_index_base}.1.ebwt"):
        print("Building Bowtie index...")
        cmd = ['bowtie-build', genome_fasta, genome_index_base]
        subprocess.run(cmd, check=True)
        print("Index built successfully")
    else:
        print("Bowtie index found, skipping build")
    
    # Step 2: Create temporary FASTA file with guide sequences
    temp_dir = tempfile.mkdtemp()
    guide_fasta = os.path.join(temp_dir, 'guides.fasta')
    create_guide_fasta(df, guide_fasta)
    
    # Step 3: Run Bowtie for different mismatch levels
    sam_files = {}
    for m in [0, 1, 2]:
        sam_file = os.path.join(temp_dir, f'alignments_m{m}.sam')
        if run_bowtie(genome_index_base, guide_fasta, m, sam_file):
            sam_files[m] = sam_file
    
    # Step 4: Parse SAM files and count off-targets for EACH guide
    print("Parsing SAM files and computing off-target counts...")
    
    # Initialize columns
    for col in ['offtarget_count_m0', 'offtarget_count_m1', 'offtarget_count_m2',
                'offtarget_in_CDS_count', 'min_offtarget_edit_distance',
                'is_unique_guide', 'weighted_offtarget_score',
                '_total_m0', '_total_m1', '_total_m2']:
        if col == 'weighted_offtarget_score':
            df[col] = 0.0  # Float column
        else:
            df[col] = 0  # Integer column
    
    # Track some stats for debugging
    total_alignments = {0: 0, 1: 0, 2: 0}
    total_offtargets = {0: 0, 1: 0, 2: 0}
    
    # Process each mismatch level
    for m, sam_file in sam_files.items():
        print(f"Processing {m} mismatches...")
        guide_alignments = parse_sam_file(sam_file, debug=(m==0 and debug))
        
        processed = 0
        for guide_id, alignments in guide_alignments.items():
            # Parse guide_id: guide_idx|sequence|pos5|pos3
            parts = guide_id.split('|')
            if len(parts) < 4:
                continue
            
            try:
                idx = int(parts[0].replace('guide_', ''))
                guide_seq = parts[1]
                target_pos_5 = int(parts[2])
                target_pos_3 = int(parts[3])
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse guide_id: {guide_id}")
                continue
            
            # Count off-targets (exclude on-target position)
            offtarget_count = 0
            total_count = len(alignments)
            
            total_alignments[m] += total_count
            
            for pos, strand in alignments:
                if is_offtarget(pos, target_pos_5, target_pos_3, margin=5):
                    offtarget_count += 1
            
            total_offtargets[m] += offtarget_count
            processed += 1
            
            # Debug first few guides for m=0
            if debug and m == 0 and processed <= 3:
                print(f"\nGuide {idx}: {guide_seq}")
                print(f"  Target: {target_pos_5}-{target_pos_3}")
                print(f"  Total alignments: {total_count}")
                print(f"  Off-targets: {offtarget_count}")
                print(f"  Alignment positions: {alignments[:5]}")
            
            # Store counts for this mismatch level
            if m == 0:
                df.at[idx, 'offtarget_count_m0'] = offtarget_count
                df.at[idx, '_total_m0'] = total_count
            elif m == 1:
                df.at[idx, 'offtarget_count_m1'] = offtarget_count
                df.at[idx, '_total_m1'] = total_count
            elif m == 2:
                df.at[idx, 'offtarget_count_m2'] = offtarget_count
                df.at[idx, '_total_m2'] = total_count
            
            # Update minimum edit distance (only if we found off-targets)
            if offtarget_count > 0:
                current_min = df.at[idx, 'min_offtarget_edit_distance']
                if m < current_min:
                    df.at[idx, 'min_offtarget_edit_distance'] = m
            
            # Update weighted score
            df.at[idx, 'weighted_offtarget_score'] += offtarget_count * (1.0 / (1.0 + m))
        
        print(f"  Processed {processed} guides")
        print(f"  Total alignments: {total_alignments[m]}, Off-targets: {total_offtargets[m]}")
    
    # Step 5: Determine unique guides
    # A guide is unique if it has exactly 1 total match (on-target) and no off-targets
    for idx in df.index:
        if (df.at[idx, '_total_m0'] == 1 and 
            df.at[idx, 'offtarget_count_m0'] == 0 and
            df.at[idx, 'offtarget_count_m1'] == 0 and
            df.at[idx, 'offtarget_count_m2'] == 0):
            df.at[idx, 'is_unique_guide'] = 1
    
    # Clean up temporary columns
    df.drop(columns=['_total_m0', '_total_m1', '_total_m2'], inplace=True, errors='ignore')
    
    # Step 6: Set min_offtarget_edit_distance to 20 for guides with no off-targets
    mask = (df['offtarget_count_m0'] == 0) & (df['offtarget_count_m1'] == 0) & (df['offtarget_count_m2'] == 0)
    df.loc[mask, 'min_offtarget_edit_distance'] = 20
    
    # Step 7: Save result
    df.to_csv(output_csv, sep='\t', index=False)
    print(f"Saved dataset with off-target features to: {output_csv}")
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir)
    print("Temporary files cleaned up")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Compute off-target features using Bowtie')
    parser.add_argument('-g', '--genome', required=True, help='Path to E. coli genome FASTA')
    parser.add_argument('-i', '--index', default='ecoli_bowtie_index', help='Bowtie index base name')
    parser.add_argument('-d', '--datasets', nargs='+', required=True, help='Input dataset TSV files')
    parser.add_argument('-o', '--output', default='combined_with_offtargets.tsv', help='Output file')
    parser.add_argument('--debug', action='store_true', help='Print debug information')
    parser.add_argument('--logfile', default='bowtie_offtarget.log', help='Log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    import sys
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, 'w')
        
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        
        def flush(self):
            self.terminal.flush()
            self.log.flush()
    
    sys.stdout = Logger(args.logfile)
    print(f"Logging to: {args.logfile}")
    print(f"Command: {' '.join(sys.argv)}\n")
    
    # Load datasets
    print("Loading datasets...")
    dfs = []
    for i, dataset_path in enumerate(args.datasets):
        df = pd.read_csv(dataset_path, sep='\t')
        df['dataset'] = i
        dfs.append(df)
        print(f"Loaded {dataset_path}: {df.shape[0]} guides")
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined dataset: {combined.shape[0]} guides")
    
    # Compute off-target features
    combined = compute_offtarget_features_bowtie(
        args.genome,
        args.index,
        combined,
        args.output,
        debug=args.debug
    )
    
    # Print summary statistics
    print("\n=== Off-target Summary ===")
    print(f"Unique guides (no off-targets): {combined['is_unique_guide'].sum()}")
    print(f"Guides with any off-targets (m0): {(combined['offtarget_count_m0'] > 0).sum()}")
    print(f"Guides with any off-targets (m1): {(combined['offtarget_count_m1'] > 0).sum()}")
    print(f"Guides with any off-targets (m2): {(combined['offtarget_count_m2'] > 0).sum()}")
    print(f"\nMean off-targets (perfect matches, m0): {combined['offtarget_count_m0'].mean():.2f}")
    print(f"Mean off-targets (≤1 mismatch): {combined['offtarget_count_m1'].mean():.2f}")
    print(f"Mean off-targets (≤2 mismatches): {combined['offtarget_count_m2'].mean():.2f}")
    
    # Calculate exact counts for reporting
    combined['exact_m1'] = combined['offtarget_count_m1'] - combined['offtarget_count_m0']
    combined['exact_m2'] = combined['offtarget_count_m2'] - combined['offtarget_count_m1']
    print(f"Mean guides with exactly 1 mismatch: {combined['exact_m1'].mean():.2f}")
    print(f"Mean guides with exactly 2 mismatches: {combined['exact_m2'].mean():.2f}")
    
    print(f"\nGuides with >10 off-targets (m2): {(combined['offtarget_count_m2'] > 10).sum()}")
    print(f"Guides with >5 off-targets (m1): {(combined['offtarget_count_m1'] > 5).sum()}")
    print(f"Guides with >1 off-target (m0): {(combined['offtarget_count_m0'] > 1).sum()}")
    
    # Show distribution
    print(f"\nOff-target distribution (m0):")
    print(combined['offtarget_count_m0'].value_counts().sort_index().head(10))
    
    print(f"\nWeighted score range: [{combined['weighted_offtarget_score'].min():.3f}, {combined['weighted_offtarget_score'].max():.3f}]")
    print(f"Weighted score mean: {combined['weighted_offtarget_score'].mean():.3f}")
    
    # Show some examples of guides with off-targets
    if (combined['offtarget_count_m0'] > 0).sum() > 0:
        print("\n=== Examples of guides with perfect match off-targets (m0) ===")
        examples = combined[combined['offtarget_count_m0'] > 0].head(5)
        for idx, row in examples.iterrows():
            print(f"Guide: {row['sequence']}, Gene: {row['genename']}, Off-targets (m0): {row['offtarget_count_m0']}")
    
    print("\nDone!")

if __name__ == '__main__':
    main()