#!/usr/bin/env python3
"""
build_cohort.py — MIMIC-CXR cohort table used by every experiment ($DATA_CSV = processed_data.csv).

Steps:
  1. master table: metadata + CheXpert labels + split + image paths + parsed report sections
                                          -> <out_dir>/mimic_cxr_master_dataset.csv
  2. portable chest X-rays, AP view, first image per study
                                          -> <out_dir>/mimic_cxr_master_dataset_filtered.csv
  3. drop rows whose JPG is missing, truncated or unreadable
                                          -> <out_dir>/processed_data.csv
  4. optional CONSORT counts (--consort)  -> <out_dir>/consort_numbers.json

The processed_data.csv of the paper is byte-identical (md5) to the step-3 output.

  python data/build_cohort.py --out_dir $COHORT_DIR          # then copy processed_data.csv to $DATA_CSV
"""
# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



# ══════════════════════════════════════════════════════════════════════════════
#  Step 1 — master table: MIMICCXRDatasetBuilder
# ══════════════════════════════════════════════════════════════════════════════

class MIMICCXRDatasetBuilder:
    """Build master MIMIC-CXR dataset from multiple sources."""
    
    def __init__(
        self,
        metadata_path: str,
        chexpert_path: str,
        split_path: str,
        reports_base_dir: str,
        images_base_dir: str,
        output_dir: str
    ):
        """
        Initialize the dataset builder.
        
        Args:
            metadata_path: Path to mimic-cxr-2.0.0-metadata.csv
            chexpert_path: Path to mimic-cxr-2.0.0-chexpert.csv
            split_path: Path to mimic-cxr-2.0.0-split.csv
            reports_base_dir: Base directory for reports
            images_base_dir: Base directory for images
            output_dir: Directory to save output
        """
        self.metadata_path = metadata_path
        self.chexpert_path = chexpert_path
        self.split_path = split_path
        self.reports_base_dir = reports_base_dir
        self.images_base_dir = images_base_dir
        self.output_dir = output_dir
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
    def load_csvs(self):
        """Load all CSV files."""
        logger.info("Loading CSV files...")
        
        logger.info(f"Loading metadata from {self.metadata_path}")
        self.metadata_df = pd.read_csv(self.metadata_path)
        logger.info(f"  Loaded {len(self.metadata_df)} metadata records")
        
        logger.info(f"Loading CheXpert labels from {self.chexpert_path}")
        self.chexpert_df = pd.read_csv(self.chexpert_path)
        logger.info(f"  Loaded {len(self.chexpert_df)} CheXpert records")
        
        logger.info(f"Loading split information from {self.split_path}")
        self.split_df = pd.read_csv(self.split_path)
        logger.info(f"  Loaded {len(self.split_df)} split records")
        
    def merge_dataframes(self):
        """Merge all dataframes together."""
        logger.info("Merging dataframes...")
        
        # Merge metadata with split info on dicom_id, study_id, subject_id
        self.merged_df = pd.merge(
            self.metadata_df,
            self.split_df,
            on=['dicom_id', 'study_id', 'subject_id'],
            how='left'
        )
        logger.info(f"  After merging with split: {len(self.merged_df)} records")
        
        # Merge with CheXpert labels on study_id and subject_id
        self.merged_df = pd.merge(
            self.merged_df,
            self.chexpert_df,
            on=['study_id', 'subject_id'],
            how='left'
        )
        logger.info(f"  After merging with CheXpert: {len(self.merged_df)} records")
        
    def construct_image_path(self, row):
        """
        Construct image path from dicom_id and subject_id.
        
        Format: /base_dir/files/p{first2}/p{subject_id}/s{study_id}/{dicom_id}.jpg
        """
        subject_id = str(row['subject_id'])
        study_id = str(row['study_id'])
        dicom_id = str(row['dicom_id'])
        
        # First two digits of subject_id for directory structure
        p_dir = f"p{subject_id[:2]}"
        
        image_path = os.path.join(
            self.images_base_dir,
            'files',
            p_dir,
            f"p{subject_id}",
            f"s{study_id}",
            f"{dicom_id}.jpg"
        )
        
        return image_path
    
    def construct_report_path(self, subject_id, study_id):
        """
        Construct report path from subject_id and study_id.
        
        Format: /base_dir/files/p{first2}/p{subject_id}/s{study_id}.txt
        """
        subject_id = str(subject_id)
        study_id = str(study_id)
        
        # First two digits of subject_id for directory structure
        p_dir = f"p{subject_id[:2]}"
        
        report_path = os.path.join(
            self.reports_base_dir,
            'files',
            p_dir,
            f"p{subject_id}",
            f"s{study_id}.txt"
        )
        
        return report_path
    
    def parse_report(self, report_path):
        """
        Parse a radiology report and extract sections.
        
        Args:
            report_path: Path to the report text file
            
        Returns:
            dict with keys: indication, findings, impression, 
                           has_indication, has_findings, has_impression
        """
        # Initialize return dictionary
        result = {
            'indication': '',
            'findings': '',
            'impression': '',
            'has_indication': False,
            'has_findings': False,
            'has_impression': False
        }
        
        # Check if file exists
        if not os.path.exists(report_path):
            return result
        
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Define section patterns (case-insensitive search for headers)
            sections = {
                'indication': r'INDICATION:\s*(.*?)(?=\n\s*[A-Z]+:|$)',
                'findings': r'FINDINGS?:\s*(.*?)(?=\n\s*[A-Z]+:|$)',
                'impression': r'IMPRESSION:\s*(.*?)(?=\n\s*[A-Z]+:|$)'
            }
            
            # Extract each section
            for section_name, pattern in sections.items():
                match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
                if match:
                    # Extract and clean the text
                    text = match.group(1).strip()
                    # Remove excessive whitespace
                    text = re.sub(r'\s+', ' ', text)
                    
                    result[section_name] = text
                    result[f'has_{section_name}'] = True
                    
        except Exception as e:
            logger.warning(f"Error parsing report {report_path}: {str(e)}")
            
        return result
    
    def add_image_paths(self):
        """Add image paths to the dataframe."""
        logger.info("Constructing image paths...")
        self.merged_df['image_path'] = self.merged_df.apply(
            self.construct_image_path, axis=1
        )
        
    def add_report_info(self):
        """Extract report information for each study."""
        logger.info("Extracting report information...")
        
        # Get unique studies to avoid redundant parsing
        unique_studies = self.merged_df[['subject_id', 'study_id']].drop_duplicates()
        
        # Dictionary to store report info by study_id
        report_info_dict = {}
        
        # Parse reports with progress bar
        for _, row in tqdm(unique_studies.iterrows(), 
                          total=len(unique_studies), 
                          desc="Parsing reports"):
            subject_id = row['subject_id']
            study_id = row['study_id']
            
            report_path = self.construct_report_path(subject_id, study_id)
            report_info = self.parse_report(report_path)
            
            report_info_dict[study_id] = report_info
        
        # Add report information to dataframe
        logger.info("Adding report information to dataframe...")
        
        report_columns = [
            'indication', 'findings', 'impression',
            'has_indication', 'has_findings', 'has_impression'
        ]
        
        for col in report_columns:
            self.merged_df[col] = self.merged_df['study_id'].map(
                lambda x: report_info_dict.get(x, {}).get(col, '' if 'has_' not in col else False)
            )
    
    def reorder_columns(self):
        """Reorder columns to match desired output format."""
        logger.info("Reordering columns...")
        
        desired_order = [
            'study_id', 'dicom_id', 'subject_id',
            'PerformedProcedureStepDescription', 'ViewPosition',
            'Rows', 'Columns', 'StudyDate', 'StudyTime',
            'ProcedureCodeSequence_CodeMeaning',
            'ViewCodeSequence_CodeMeaning',
            'PatientOrientationCodeSequence_CodeMeaning',
            'image_path',
            'indication', 'findings', 'impression',
            'has_indication', 'has_findings', 'has_impression',
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
            'Lung Opacity', 'No Finding', 'Pleural Effusion',
            'Pleural Other', 'Pneumonia', 'Pneumothorax',
            'Support Devices',
            'split'
        ]
        
        # Check which columns exist
        existing_columns = [col for col in desired_order if col in self.merged_df.columns]
        
        # Reorder
        self.merged_df = self.merged_df[existing_columns]
        
    def save_dataset(self, filename='mimic_cxr_master_dataset.csv'):
        """Save the final dataset."""
        output_path = os.path.join(self.output_dir, filename)
        logger.info(f"Saving dataset to {output_path}...")
        
        self.merged_df.to_csv(output_path, index=False)
        logger.info(f"Dataset saved successfully with {len(self.merged_df)} records")
        
        # Print summary statistics
        self.print_summary()
        
    def print_summary(self):
        """Print summary statistics of the dataset."""
        logger.info("\n" + "="*60)
        logger.info("DATASET SUMMARY")
        logger.info("="*60)
        
        logger.info(f"Total records: {len(self.merged_df)}")
        logger.info(f"Unique studies: {self.merged_df['study_id'].nunique()}")
        logger.info(f"Unique subjects: {self.merged_df['subject_id'].nunique()}")
        
        if 'split' in self.merged_df.columns:
            logger.info("\nSplit distribution:")
            split_counts = self.merged_df['split'].value_counts()
            for split, count in split_counts.items():
                logger.info(f"  {split}: {count} ({count/len(self.merged_df)*100:.1f}%)")
        
        logger.info("\nReport sections availability:")
        logger.info(f"  Has indication: {self.merged_df['has_indication'].sum()} ({self.merged_df['has_indication'].sum()/len(self.merged_df)*100:.1f}%)")
        logger.info(f"  Has findings: {self.merged_df['has_findings'].sum()} ({self.merged_df['has_findings'].sum()/len(self.merged_df)*100:.1f}%)")
        logger.info(f"  Has impression: {self.merged_df['has_impression'].sum()} ({self.merged_df['has_impression'].sum()/len(self.merged_df)*100:.1f}%)")
        
        if 'ViewPosition' in self.merged_df.columns:
            logger.info("\nView position distribution:")
            view_counts = self.merged_df['ViewPosition'].value_counts()
            for view, count in view_counts.items():
                logger.info(f"  {view}: {count}")
        
        logger.info("="*60 + "\n")
    
    def build(self):
        """Execute the complete pipeline."""
        logger.info("Starting MIMIC-CXR master dataset creation...")
        logger.info("="*60)
        
        self.load_csvs()
        self.merge_dataframes()
        self.add_image_paths()
        self.add_report_info()
        self.reorder_columns()
        self.save_dataset()
        
        logger.info("Dataset creation completed successfully!")


# ══════════════════════════════════════════════════════════════════════════════
#  Step 2 — filter
# ══════════════════════════════════════════════════════════════════════════════

def filter_portable_ap_one_per_study(input_path, output_path):
    """Portable chest X-rays, AP view, first image per study."""
    print("Loading master dataset...")
    df = pd.read_csv(input_path)
    print(f"Original dataset: {len(df)} images, {df['study_id'].nunique()} studies")

    # Filter 1: Keep only portable chest X-rays
    print("\nApplying Filter 1: Portable chest X-rays only...")
    df_filtered = df[df['PerformedProcedureStepDescription'].str.contains('portable', case=False, na=False)]
    print(f"After portable filter: {len(df_filtered)} images, {df_filtered['study_id'].nunique()} studies")

    # Filter 2: Keep only AP view position
    print("\nApplying Filter 2: AP view position only...")
    df_filtered = df_filtered[df_filtered['ViewPosition'] == 'AP']
    print(f"After AP filter: {len(df_filtered)} images, {df_filtered['study_id'].nunique()} studies")

    # Filter 3: Keep only first image per study
    print("\nApplying Filter 3: One image per study...")
    df_filtered = df_filtered.groupby('study_id').first().reset_index()
    print(f"After one-per-study filter: {len(df_filtered)} images, {df_filtered['study_id'].nunique()} studies")

    # Save filtered dataset
    print(f"\nSaving filtered dataset to {output_path}...")
    df_filtered.to_csv(output_path, index=False)

    print("\n" + "="*60)
    print("FILTERING COMPLETE")
    print("="*60)
    print(f"Original: {len(df)} images")
    print(f"Filtered: {len(df_filtered)} images ({len(df_filtered)/len(df)*100:.1f}%)")
    print(f"Output: {output_path}")
    print("="*60)
    return df_filtered


# ══════════════════════════════════════════════════════════════════════════════
#  Step 3 — image validation: DatasetValidator
# ══════════════════════════════════════════════════════════════════════════════

class DatasetValidator:
    """Validate MIMIC-CXR dataset and filter out problematic samples"""
    
    def __init__(self, csv_path: str, base_dir: str = None):
        """
        Initialize validator
        
        Args:
            csv_path: Path to CSV file
            base_dir: Base directory (auto-detected if None)
        """
        self.csv_path = csv_path
        
        # Auto-detect base directory if not provided
        if base_dir is None:
            csv_abs_path = Path(csv_path).absolute()
            # Assume CSV is in processed_data/ subdirectory
            if 'processed_data' in str(csv_abs_path):
                self.base_dir = csv_abs_path.parent.parent
            else:
                self.base_dir = csv_abs_path.parent
        else:
            self.base_dir = Path(base_dir)
        
        logger.info(f"Base directory: {self.base_dir}")
        logger.info(f"CSV path: {self.csv_path}")
        
        self.issues = {
            'missing_file': [],
            'truncated_image': [],
            'corrupted_image': [],
            'invalid_path': [],
            'other_error': []
        }
        
        self.df = None
        self.valid_df = None
    
    def load_csv(self):
        """Load CSV file"""
        logger.info(f"Loading CSV from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(self.df)} samples")
        
        # Check for image_path column
        if 'image_path' not in self.df.columns:
            raise ValueError("CSV must have 'image_path' column")
        
        return self.df
    
    def validate_image(self, image_path: str, study_id: str) -> tuple[bool, str]:
        """
        Validate a single image
        
        Args:
            image_path: Path to image file
            study_id: Study ID for logging
        
        Returns:
            (is_valid, error_message)
        """
        # Check if path looks valid
        if pd.isna(image_path) or not image_path:
            return False, "invalid_path"
        
        # Convert to absolute path if relative
        if not os.path.isabs(image_path):
            # Try multiple possible base paths
            possible_paths = [
                image_path,
                os.path.join(self.base_dir, image_path),
                os.path.join(self.base_dir, os.path.basename(image_path)),
            ]
            
            image_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    image_path = path
                    break
            
            if image_path is None:
                return False, "missing_file"
        
        # Check if file exists
        if not os.path.exists(image_path):
            return False, "missing_file"
        
        # Check if file has reasonable size
        file_size = os.path.getsize(image_path)
        if file_size < 100:  # Less than 100 bytes is suspicious
            return False, "corrupted_image"
        
        # Try to load image
        try:
            with Image.open(image_path) as img:
                # Force load the image data
                img.load()
                
                # Check image properties
                if img.size[0] < 10 or img.size[1] < 10:
                    return False, "corrupted_image"
                
                # Try to convert to RGB (ensures image is valid)
                img.convert('RGB')
            
            return True, None
        
        except OSError as e:
            error_msg = str(e).lower()
            if 'truncated' in error_msg:
                return False, "truncated_image"
            else:
                return False, "corrupted_image"
        
        except Exception as e:
            logger.debug(f"Unexpected error for {study_id}: {e}")
            return False, "other_error"
    
    def validate_all(self, show_progress: bool = True):
        """
        Validate all images in dataset
        
        Args:
            show_progress: Show progress bar
        
        Returns:
            DataFrame with only valid samples
        """
        if self.df is None:
            self.load_csv()
        
        logger.info(f"\nValidating {len(self.df)} images...")
        
        valid_indices = []
        
        pbar = tqdm(
            self.df.iterrows(),
            total=len(self.df),
            desc="Validating images",
            disable=not show_progress
        )
        
        for idx, row in pbar:
            study_id = str(row.get('study_id', idx))
            image_path = row['image_path']
            
            is_valid, error_type = self.validate_image(image_path, study_id)
            
            if is_valid:
                valid_indices.append(idx)
            else:
                self.issues[error_type].append({
                    'index': idx,
                    'study_id': study_id,
                    'image_path': image_path,
                    'error': error_type
                })
        
        # Create cleaned dataframe
        self.valid_df = self.df.loc[valid_indices].reset_index(drop=True)
        
        logger.info(f"\n✓ Validation complete!")
        logger.info(f"  Valid samples: {len(self.valid_df)}")
        logger.info(f"  Invalid samples: {len(self.df) - len(self.valid_df)}")
        
        return self.valid_df
    
    def print_report(self):
        """Print detailed validation report"""
        total_issues = sum(len(issues) for issues in self.issues.values())
        
        print("\n" + "="*80)
        print("VALIDATION REPORT")
        print("="*80)
        print(f"\nTotal samples: {len(self.df)}")
        print(f"Valid samples: {len(self.valid_df)}")
        print(f"Invalid samples: {total_issues}")
        print(f"Success rate: {len(self.valid_df) / len(self.df) * 100:.2f}%")
        
        print("\n" + "-"*80)
        print("Issues by type:")
        print("-"*80)
        
        for issue_type, issues in self.issues.items():
            if issues:
                print(f"  {issue_type}: {len(issues)}")
        
        # Show sample of each issue type
        print("\n" + "-"*80)
        print("Sample problematic files:")
        print("-"*80)
        
        for issue_type, issues in self.issues.items():
            if issues:
                print(f"\n{issue_type.upper()} (showing first 5):")
                for issue in issues[:5]:
                    print(f"  Study ID: {issue['study_id']}")
                    print(f"  Path: {issue['image_path']}")
                    print()
        
        # Split statistics
        if 'split' in self.valid_df.columns:
            print("\n" + "-"*80)
            print("Valid samples by split:")
            print("-"*80)
            for split in ['train', 'val', 'test']:
                count = len(self.valid_df[self.valid_df['split'] == split])
                if count > 0:
                    print(f"  {split}: {count}")
        
        print("="*80)
    
    def save_cleaned_csv(self, output_path: str):
        """Save cleaned dataset to CSV"""
        if self.valid_df is None:
            raise ValueError("Must run validate_all() first")
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save cleaned CSV
        self.valid_df.to_csv(output_path, index=False)
        logger.info(f"\n✓ Saved cleaned dataset to: {output_path}")
        logger.info(f"  Total samples: {len(self.valid_df)}")
    
    def save_issues_report(self, output_path: str):
        """Save detailed issues report to CSV"""
        all_issues = []
        for issue_type, issues in self.issues.items():
            for issue in issues:
                all_issues.append({
                    'study_id': issue['study_id'],
                    'image_path': issue['image_path'],
                    'issue_type': issue_type,
                    'index': issue['index']
                })
        
        if all_issues:
            issues_df = pd.DataFrame(all_issues)
            issues_df.to_csv(output_path, index=False)
            logger.info(f"✓ Saved issues report to: {output_path}")
        else:
            logger.info("No issues found, skipping issues report")
    
    def get_statistics(self):
        """Get detailed statistics"""
        stats = {
            'total_samples': len(self.df),
            'valid_samples': len(self.valid_df),
            'invalid_samples': len(self.df) - len(self.valid_df),
            'success_rate': len(self.valid_df) / len(self.df) * 100,
            'issues_by_type': {k: len(v) for k, v in self.issues.items() if v}
        }
        
        if 'split' in self.valid_df.columns:
            stats['valid_by_split'] = self.valid_df['split'].value_counts().to_dict()
        
        return stats


# ══════════════════════════════════════════════════════════════════════════════
#  Step 4 — CONSORT counts: load_data, get_consort_numbers
# ══════════════════════════════════════════════════════════════════════════════

def load_data(filepath: str) -> pd.DataFrame:
    """Load the master CSV file."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows\n")
    return df


def get_consort_numbers(df: pd.DataFrame) -> dict:
    """
    Calculate CONSORT diagram numbers at each filtering step.
    
    Returns a dictionary with counts at each stage.
    """
    results = {}
    
    # ==========================================================================
    # INITIAL COUNTS (Before any filtering)
    # ==========================================================================
    results['initial'] = {
        'total_images': len(df),
        'unique_studies': df['study_id'].nunique(),
        'unique_subjects': df['subject_id'].nunique(),
        'unique_dicom_ids': df['dicom_id'].nunique(),
    }
    
    print("=" * 70)
    print("INITIAL DATASET (MIMIC-CXR-JPG v2.1.0)")
    print("=" * 70)
    print(f"  Total images:      {results['initial']['total_images']:,}")
    print(f"  Unique studies:    {results['initial']['unique_studies']:,}")
    print(f"  Unique subjects:   {results['initial']['unique_subjects']:,}")
    
    # ==========================================================================
    # STEP 1: Filter to Portable chest X-rays only
    # ==========================================================================
    print("\n" + "-" * 70)
    print("STEP 1: Filter to Portable chest X-rays only")
    print("-" * 70)
    
    # Check PerformedProcedureStepDescription for "Portable" keyword
    df['is_portable'] = df['PerformedProcedureStepDescription'].fillna('').str.contains('portable', case=False)
    
    portable_counts = df['is_portable'].value_counts()
    print("\nPortable status distribution:")
    print(f"  Portable:     {portable_counts.get(True, 0):,} ({100*portable_counts.get(True, 0)/len(df):.1f}%)")
    print(f"  Non-portable: {portable_counts.get(False, 0):,} ({100*portable_counts.get(False, 0)/len(df):.1f}%)")
    
    df_portable = df[df['is_portable']].copy()
    df_portable = df_portable.drop(columns=['is_portable'])
    df = df.drop(columns=['is_portable'])
    
    excluded_step1 = len(df) - len(df_portable)
    
    results['step1_portable_filter'] = {
        'excluded': excluded_step1,
        'remaining_images': len(df_portable),
        'remaining_studies': df_portable['study_id'].nunique(),
        'remaining_subjects': df_portable['subject_id'].nunique(),
    }
    
    print(f"\nExcluded (non-portable): {excluded_step1:,}")
    print(f"Remaining images:        {results['step1_portable_filter']['remaining_images']:,}")
    print(f"Remaining studies:       {results['step1_portable_filter']['remaining_studies']:,}")
    print(f"Remaining subjects:      {results['step1_portable_filter']['remaining_subjects']:,}")
    
    # ==========================================================================
    # STEP 2: Filter to AP view position only
    # ==========================================================================
    print("\n" + "-" * 70)
    print("STEP 2: Filter to AP view position only")
    print("-" * 70)
    
    # Show view position distribution after portable filter
    view_counts = df_portable['ViewPosition'].value_counts()
    print("\nView position distribution (among portable X-rays):")
    for view, count in view_counts.items():
        print(f"  {view}: {count:,} ({100*count/len(df_portable):.1f}%)")
    
    df_ap = df_portable[df_portable['ViewPosition'] == 'AP'].copy()
    
    excluded_step2 = len(df_portable) - len(df_ap)
    
    results['step2_ap_filter'] = {
        'excluded': excluded_step2,
        'remaining_images': len(df_ap),
        'remaining_studies': df_ap['study_id'].nunique(),
        'remaining_subjects': df_ap['subject_id'].nunique(),
    }
    
    print(f"\nExcluded (non-AP views): {excluded_step2:,}")
    print(f"Remaining images:        {results['step2_ap_filter']['remaining_images']:,}")
    print(f"Remaining studies:       {results['step2_ap_filter']['remaining_studies']:,}")
    print(f"Remaining subjects:      {results['step2_ap_filter']['remaining_subjects']:,}")
    
    # ==========================================================================
    # STEP 3: Keep one image per study (first image)
    # ==========================================================================
    print("\n" + "-" * 70)
    print("STEP 3: One image per study (keep first)")
    print("-" * 70)
    
    # Count images per study before deduplication
    images_per_study = df_ap.groupby('study_id').size()
    
    print("\nImages per study distribution (before deduplication):")
    img_count_dist = images_per_study.value_counts().sort_index()
    for n_images, count in img_count_dist.items():
        print(f"  {n_images} image(s): {count:,} studies")
    
    # Count how many studies have multiple images
    multi_image_studies = (images_per_study > 1).sum()
    extra_images = len(df_ap) - df_ap['study_id'].nunique()
    
    print(f"\nStudies with multiple images: {multi_image_studies:,}")
    print(f"Extra images to remove:       {extra_images:,}")
    
    # Keep first image per study (matching your filtering script)
    df_final = df_ap.groupby('study_id').first().reset_index()
    
    excluded_step3 = len(df_ap) - len(df_final)
    
    results['step3_one_per_study'] = {
        'excluded': excluded_step3,
        'multi_image_studies': multi_image_studies,
        'remaining_images': len(df_final),
        'remaining_studies': df_final['study_id'].nunique(),
        'remaining_subjects': df_final['subject_id'].nunique(),
    }
    
    print(f"\nExcluded (extra images):  {excluded_step3:,}")
    print(f"Remaining images:         {results['step3_one_per_study']['remaining_images']:,}")
    print(f"Remaining studies:        {results['step3_one_per_study']['remaining_studies']:,}")
    print(f"Remaining subjects:       {results['step3_one_per_study']['remaining_subjects']:,}")
    
    # ==========================================================================
    # STEP 4: Filter to reports with FINDINGS and IMPRESSION sections
    # ==========================================================================
    print("\n" + "-" * 70)
    print("STEP 4: Filter to reports with FINDINGS and IMPRESSION sections")
    print("-" * 70)
    
    # Check section availability
    has_findings = df_final['has_findings'] == True
    has_impression = df_final['has_impression'] == True
    has_indication = df_final['has_indication'] == True
    
    print("\nSection availability (after one-per-study filter):")
    print(f"  Has FINDINGS:   {has_findings.sum():,} ({100*has_findings.mean():.1f}%)")
    print(f"  Has IMPRESSION: {has_impression.sum():,} ({100*has_impression.mean():.1f}%)")
    print(f"  Has INDICATION: {has_indication.sum():,} ({100*has_indication.mean():.1f}%)")
    
    # Detailed breakdown
    print("\nDetailed breakdown:")
    print(f"  Has both FINDINGS and IMPRESSION:    {(has_findings & has_impression).sum():,}")
    print(f"  Has FINDINGS only:                   {(has_findings & ~has_impression).sum():,}")
    print(f"  Has IMPRESSION only:                 {(~has_findings & has_impression).sum():,}")
    print(f"  Has neither:                         {(~has_findings & ~has_impression).sum():,}")
    
    # Apply filter: must have both FINDINGS and IMPRESSION
    df_final_filtered = df_final[has_findings & has_impression].copy()
    
    excluded_step4 = len(df_final) - len(df_final_filtered)
    
    results['step4_report_sections'] = {
        'excluded_no_findings': (~has_findings).sum(),
        'excluded_no_impression': (~has_impression).sum(),
        'excluded_total': excluded_step4,
        'remaining_images': len(df_final_filtered),
        'remaining_studies': df_final_filtered['study_id'].nunique(),
        'remaining_subjects': df_final_filtered['subject_id'].nunique(),
        'with_indication': (df_final_filtered['has_indication'] == True).sum(),
    }
    
    print(f"\nExcluded (missing FINDINGS or IMPRESSION): {excluded_step4:,}")
    print(f"Remaining studies:                         {results['step4_report_sections']['remaining_studies']:,}")
    print(f"Remaining subjects:                        {results['step4_report_sections']['remaining_subjects']:,}")
    print(f"  - With INDICATION section:               {results['step4_report_sections']['with_indication']:,}")
    
    # Update df_final to the filtered version
    df_final = df_final_filtered
    
    # ==========================================================================
    # FINAL COHORT: Split by train/val/test
    # ==========================================================================
    print("\n" + "=" * 70)
    print("FINAL ANALYTICAL COHORT (by split)")
    print("=" * 70)
    
    split_counts = df_final.groupby('split').agg({
        'dicom_id': 'count',
        'subject_id': 'nunique'
    }).rename(columns={
        'dicom_id': 'studies',
        'subject_id': 'subjects'
    })
    
    results['final_splits'] = {}
    for split in ['train', 'validate', 'test']:
        if split in split_counts.index:
            results['final_splits'][split] = {
                'studies': int(split_counts.loc[split, 'studies']),
                'subjects': int(split_counts.loc[split, 'subjects']),
            }
            print(f"\n{split.upper()}:")
            print(f"  Studies:  {results['final_splits'][split]['studies']:,}")
            print(f"  Subjects: {results['final_splits'][split]['subjects']:,}")
        else:
            # Check for alternative naming
            alt_names = {'validate': 'val', 'val': 'validate'}
            alt = alt_names.get(split)
            if alt and alt in split_counts.index:
                results['final_splits'][split] = {
                    'studies': int(split_counts.loc[alt, 'studies']),
                    'subjects': int(split_counts.loc[alt, 'subjects']),
                }
                print(f"\n{split.upper()}:")
                print(f"  Studies:  {results['final_splits'][split]['studies']:,}")
                print(f"  Subjects: {results['final_splits'][split]['subjects']:,}")
    
    # Show all unique split values
    print(f"\nUnique split values in data: {df_final['split'].unique().tolist()}")
    
    # ==========================================================================
    # SUMMARY TABLE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("CONSORT FLOW SUMMARY")
    print("=" * 70)
    
    summary_data = [
        ("Initial MIMIC-CXR-JPG dataset", 
         results['initial']['total_images'],
         results['initial']['unique_studies'],
         results['initial']['unique_subjects'],
         ""),
        ("After Portable filter",
         results['step1_portable_filter']['remaining_images'],
         results['step1_portable_filter']['remaining_studies'],
         results['step1_portable_filter']['remaining_subjects'],
         f"-{results['step1_portable_filter']['excluded']:,} (non-portable)"),
        ("After AP view filter",
         results['step2_ap_filter']['remaining_images'],
         results['step2_ap_filter']['remaining_studies'],
         results['step2_ap_filter']['remaining_subjects'],
         f"-{results['step2_ap_filter']['excluded']:,} (non-AP)"),
        ("After one-per-study filter",
         results['step3_one_per_study']['remaining_images'],
         results['step3_one_per_study']['remaining_studies'],
         results['step3_one_per_study']['remaining_subjects'],
         f"-{results['step3_one_per_study']['excluded']:,} (duplicates)"),
        ("After FINDINGS+IMPRESSION filter",
         results['step4_report_sections']['remaining_images'],
         results['step4_report_sections']['remaining_studies'],
         results['step4_report_sections']['remaining_subjects'],
         f"-{results['step4_report_sections']['excluded_total']:,} (missing sections)"),
    ]
    
    print(f"\n{'Stage':<40} {'Images':>12} {'Studies':>12} {'Subjects':>12} {'Excluded':>25}")
    print("-" * 105)
    for stage, images, studies, subjects, excluded in summary_data:
        print(f"{stage:<40} {images:>12,} {studies:>12,} {subjects:>12,} {excluded:>25}")
    
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point chaining the steps
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(repo_config.COHORT_DIR))
    p.add_argument("--metadata_dir", default=str(repo_config.MIMIC_METADATA_DIR),
                   help="folder with mimic-cxr-2.0.0-{metadata,chexpert,split}.csv")
    p.add_argument("--reports_dir", default=str(repo_config.MIMIC_REPORT_FILES))
    p.add_argument("--images_dir", default=str(repo_config.MIMIC_JPG_FILES))
    p.add_argument("--issues_report", default=None, help="CSV of removed images (step 3)")
    p.add_argument("--consort", action="store_true", help="also write consort_numbers.json")
    p.add_argument("--no-progress", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # step 1 (create_master_csv.py main)
    builder = MIMICCXRDatasetBuilder(
        metadata_path=os.path.join(a.metadata_dir, "mimic-cxr-2.0.0-metadata.csv"),
        chexpert_path=os.path.join(a.metadata_dir, "mimic-cxr-2.0.0-chexpert.csv"),
        split_path=os.path.join(a.metadata_dir, "mimic-cxr-2.0.0-split.csv"),
        reports_base_dir=a.reports_dir,
        images_base_dir=a.images_dir,
        output_dir=a.out_dir,
    )
    builder.build()
    master = os.path.join(a.out_dir, "mimic_cxr_master_dataset.csv")

    # step 2 (filter_data.py)
    filtered = os.path.join(a.out_dir, "mimic_cxr_master_dataset_filtered.csv")
    filter_portable_ap_one_per_study(master, filtered)

    # step 3 (remove_missing_png.py main, --base-dir auto)
    final = os.path.join(a.out_dir, "processed_data.csv")
    validator = DatasetValidator(filtered, None)
    validator.load_csv()
    validator.validate_all(show_progress=not a.no_progress)
    validator.print_report()
    validator.save_cleaned_csv(final)
    if a.issues_report:
        validator.save_issues_report(a.issues_report)
    stats = validator.get_statistics()
    print(f"processed_data.csv: kept {stats['valid_samples']}, removed {stats['invalid_samples']} -> {final}")

    # step 4 (get_consort_numbers.py main)
    if a.consort:
        results = get_consort_numbers(load_data(master))
        with open(os.path.join(a.out_dir, "consort_numbers.json"), "w") as f:
            json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))  # numpy ints


if __name__ == "__main__":
    main()
