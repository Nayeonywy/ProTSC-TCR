#!/bin/bash

# Set the directory containing your .pdb files
PDB_DIR="./test"
#PDB_DIR="./aaa"
# Set the output directory
OUT_DIR="./result"


# Set the config file location
CONFIG="./configs/test/codesign_single.yml"
#CONFIG="./configs/test/fixbb.yml"
# Loop through all .pdb files in the directory
for pdb_file in "$PDB_DIR"/*.pdb; do
    # Check if the file exists (to avoid errors in empty directories)
    if [ -f "$pdb_file" ]; then
        # Get the base name of the pdb file (without path)
        pdb_name=$(basename "$pdb_file")

        # Define the output path for each file
        out_file="$OUT_DIR/$pdb_name"

        # Run the Python script on the .pdb file
        echo "Running design_pdb.py for $pdb_file"
        python design_pdb.py "$pdb_file" --config "$CONFIG" --out_root "$OUT_DIR"

        # Optional: If you want to include the heavy and light chains
        # python design_pdb.py "$pdb_file" --config "$CONFIG" --heavy "H" --light "L" --out_root "$OUT_DIR"
    fi
done

echo "Finished processing all PDB files."


