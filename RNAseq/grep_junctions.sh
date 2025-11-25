#!/bin/bash

# Input parameters
tgz_archive="$1"
word_list_file="$2"
output_file="$3"

# Create a temporary directory
temp_dir=$(mktemp -d)

# Extract the TGZ archive
tar -xzf "$tgz_archive" -C "$temp_dir"

# Process each gzipped file
find "$temp_dir" -type f -wholename "*/GRCh37/pyIPSA/J6/*.gz" | while read -r gz_file; do
    # Get relative path without temp dir prefix
    rel_path="${gz_file#$temp_dir/}"
    
    # Grep through the gzipped file for each word in the word list
    zgrep -f "$word_list_file" "$gz_file" | while read -r line; do
        # Output format: filename grepped_line
        echo -e "$rel_path\t$line" >> "$output_file"
    done
done

# Clean up
rm -rf "$temp_dir"