# AI Deduplication Engine - Main system for finding duplicate products

import pandas as pd
import numpy as np
import joblib
import time
from itertools import combinations
from collections import defaultdict
import re
import warnings
warnings.filterwarnings('ignore')

try:
    from Feature_Extraction_System import OptimalTrainingDataGenerator
except ImportError:
    print("⚠️  Warning: Could not import Feature_Extraction_System")
    OptimalTrainingDataGenerator = None

class ImprovedUltraPrecisePipeline:
    # Main AI deduplication pipeline class
    
    def __init__(self, model_path="Trained_Deduplication_Model.pkl"):
        # Initialize AI system and load trained model
        print(" Starting up the AI Deduplication System...")
        
        # Load trained AI model
        self.model_package = joblib.load(model_path)
        self.model = self.model_package['model']
        self.scaler = self.model_package.get('scaler')
        self.use_scaled = self.model_package['use_scaled']
        self.feature_names = self.model_package['feature_names']
        
        # Load feature extraction system
        if OptimalTrainingDataGenerator:
            self.feature_generator = OptimalTrainingDataGenerator()
        else:
            print("⚠️  Warning: Feature extraction system not available")
            self.feature_generator = None
        
        # Set confidence thresholds
        self.auto_accept_threshold = 0.95
        self.manual_review_threshold = 0.85
        self.reject_threshold = 0.80
        self.batch_size = 5000
        
        print(f"   ✅ Model: {self.model_package['model_name']}")
        print(f"    Auto-Accept: ≥{self.auto_accept_threshold}")
        print(f"    Manual Review: {self.manual_review_threshold}-{self.auto_accept_threshold}")
        print(f"    Reject Below: <{self.reject_threshold}")
    
    def extract_model_codes(self, text):
        # Extract model codes and specifications
        if pd.isna(text):
            return set()
        
        text = str(text).upper()
        codes = set()
        
        patterns = [
            r'\bDN\d+\b',
            r'\b\d+/\d+(?:\"|\'\')\b',
            r'\b[A-Z]{2,}\d+[A-Z]*\b',
            r'\b\d+[A-Z]+\b',
            r'\b[A-Z]+\d+[A-Z]*-[A-Z]+\b',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            codes.update(matches)
        
        return codes
    
    def extract_specifications(self, text):
        # Extract technical specifications and dimensions
        if pd.isna(text):
            return {}
        
        text = str(text).upper()
        specs = {}
        
        # Power ratings
        power_match = re.search(r'(\d+(?:\.\d+)?)\s*KW', text)
        if power_match:
            specs['power_kw'] = float(power_match.group(1))
        
        # BTU ratings
        btu_match = re.search(r'(\d+)\s*BTU', text)
        if btu_match:
            specs['btu'] = int(btu_match.group(1))
        
        # Dimension patterns
        dim_patterns = [
            r'/(\d+(?:\.\d+)?)(MM|CM|INCH|")',
            r'(\d+(?:\.\d+)?)\s*(MM|CM|M|INCH|"|\'\')',
            r'(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)\s*(MM|CM|M)',
            r'\b(\d+(?:\.\d+)?)(MM|CM)\b',
        ]
        
        dimensions = []
        dimension_units = []
        
        for pattern in dim_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) == 2:
                    dimensions.append(float(match[0]))
                    dimension_units.append(match[1])
                elif len(match) == 3:
                    dimensions.extend([float(match[0]), float(match[1])])
                    dimension_units.extend([match[2], match[2]])
        
        if dimensions:
            specs['dimensions'] = sorted(set(dimensions))
            specs['dimension_units'] = list(set(dimension_units))
        
        return specs
    
    def advanced_rule_based_checks(self, product1, product2):
        # Advanced rule-based sanity checks
        p1_upper = str(product1).upper()
        p2_upper = str(product2).upper()
        
        codes1 = self.extract_model_codes(product1)
        codes2 = self.extract_model_codes(product2)
        specs1 = self.extract_specifications(product1)
        specs2 = self.extract_specifications(product2)
        
        checks = {
            'brand_match': self._check_brand_match(p1_upper, p2_upper),
            'model_code_match': self._check_model_codes(codes1, codes2),
            'spec_match': self._check_specifications(specs1, specs2),
            'type_match': self._check_product_types(p1_upper, p2_upper),
            'size_compatibility': self._check_size_compatibility(specs1, specs2),
            'color_compatibility': self._check_color_compatibility(p1_upper, p2_upper),
            'attribute_compatibility': self._check_attribute_compatibility(p1_upper, p2_upper),
            'contradictory_terms': self._check_contradictory_terms(p1_upper, p2_upper)
        }
        
        return checks
    
    def _check_brand_match(self, text1, text2):
        # Check if brands match
        brand1 = text1.split('/')[0].split()[0] if text1 else ""
        brand2 = text2.split('/')[0].split()[0] if text2 else ""
        
        if len(brand1) >= 3 and len(brand2) >= 3:
            return brand1 == brand2
        
        return True
    
    def _check_model_codes(self, codes1, codes2):
        # Check if model codes are compatible
        if not codes1 or not codes2:
            return True
        
        overlap = codes1.intersection(codes2)
        
        if codes1 and codes2 and not overlap:
            return False
        
        return True
    
    def _check_specifications(self, specs1, specs2):
        # Check if specifications are compatible
        if 'power_kw' in specs1 and 'power_kw' in specs2:
            if abs(specs1['power_kw'] - specs2['power_kw']) > 0.1:
                return False
        
        if 'btu' in specs1 and 'btu' in specs2:
            if abs(specs1['btu'] - specs2['btu']) > 100:
                return False
        
        return True
    
    def _check_product_types(self, text1, text2):
        # Check if product types are compatible
        type_keywords = {
            'valve': ['VALVE'],
            'sleeve': ['SLEEVE'], 
            'couples': ['COUPLES'],
            'swagelok': ['SWAGELOK'],
            'console': ['CONSOLE'],
            'controller': ['CONTROLLER'],
            'screen': ['SCREEN'],
            'touch': ['TOUCH'],
        }
        
        type1 = None
        type2 = None
        
        for type_name, keywords in type_keywords.items():
            if any(kw in text1 for kw in keywords):
                type1 = type_name
            if any(kw in text2 for kw in keywords):
                type2 = type_name
        
        if type1 and type2 and type1 != type2:
            return False
        
        return True
    
    def _check_size_compatibility(self, specs1, specs2):
        # Check if sizes are compatible
        if 'dimensions' in specs1 and 'dimensions' in specs2:
            dims1 = specs1['dimensions']
            dims2 = specs2['dimensions']
            
            if dims1 and dims2:
                primary1 = dims1[0]
                primary2 = dims2[0]
                
                if primary1 > 0 and primary2 > 0:
                    ratio = max(primary1, primary2) / min(primary1, primary2)
                    if ratio > 1.2:
                        return False
        
        return True
    
    def _check_color_compatibility(self, text1, text2):
        # Check if two products have conflicting colors
        
        def extract_colors(text):
            # Find all color words in a product name
            color_patterns = [
                r'\b(BLACK|WHITE|RED|BLUE|GREEN|YELLOW|ORANGE|PURPLE|PINK|BROWN|GREY|GRAY|SILVER|GOLD)\b',
                r'\b(BLK|WHT|YLW|GRN|BLU|ORG|PNK|BRN|GRY|SLV|GLD)\b',
                r'\b(CLEAR|TRANSPARENT|OPAQUE|MATTE|GLOSSY|CREAM|BEIGE|TAN)\b',
                r'\b(DARK|LIGHT|BRIGHT|PALE|DEEP)\s+\w+\b',
            ]
            
            colors = set()
            for pattern in color_patterns:
                matches = re.findall(pattern, text)
                colors.update(matches)
            
            return colors
        
        colors1 = extract_colors(text1)
        colors2 = extract_colors(text2)
        
        if colors1 and colors2:
            overlap = colors1.intersection(colors2)
            if not overlap:
                return False
        
        return True
    
    def _check_attribute_compatibility(self, text1, text2):
        # Check for conflicting product attributes
        
        def extract_attributes(text):
            attributes = {}
            
            # Material patterns
            material_patterns = [
                r'\b(STEEL|ALUMINUM|PLASTIC|RUBBER|LEATHER|FABRIC|WOOD|GLASS|CERAMIC)\b',
                r'\b(STAINLESS|CARBON|TITANIUM|COPPER|BRASS|IRON)\b'
            ]
            
            materials = set()
            for pattern in material_patterns:
                materials.update(re.findall(pattern, text))
            if materials:
                attributes['materials'] = materials
            
            return attributes
        
        attrs1 = extract_attributes(text1)
        attrs2 = extract_attributes(text2)
        
        if 'materials' in attrs1 and 'materials' in attrs2:
            if not attrs1['materials'].intersection(attrs2['materials']):
                return False
        
        return True
    
    def _check_contradictory_terms(self, text1, text2):
        # Detect contradictory/opposing terms
        
        def get_contradictory_pairs():
            return [
                (r'\bWITH\b', r'\bWITHOUT\b'),
                (r'\bINCLUDING\b', r'\bEXCLUDING\b'),
                (r'\bOVER\b', r'\bUNDER\b'),
                (r'\bABOVE\b', r'\bBELOW\b'),
                (r'\bTOP\b', r'\bBOTTOM\b'),
                (r'\bUPPER\b', r'\bLOWER\b'),
                (r'\bLEFT\b', r'\bRIGHT\b'),
                (r'\bFRONT\b', r'\bBACK\b'),
                (r'\bOPEN\b', r'\bCLOSED\b'),
                (r'\bACTIVE\b', r'\bINACTIVE\b'),
                (r'\bLARGE\b', r'\bSMALL\b'),
                (r'\bHIGH\b', r'\bLOW\b'),
                (r'\bNEW\b', r'\bOLD\b'),
            ]
        
        contradictory_pairs = get_contradictory_pairs()
        
        for term1_pattern, term2_pattern in contradictory_pairs:
            has_term1_in_text1 = bool(re.search(term1_pattern, text1))
            has_term2_in_text1 = bool(re.search(term2_pattern, text1))
            has_term1_in_text2 = bool(re.search(term1_pattern, text2))
            has_term2_in_text2 = bool(re.search(term2_pattern, text2))
            
            if (has_term1_in_text1 and has_term2_in_text2) or (has_term2_in_text1 and has_term1_in_text2):
                return False
        
        return True
    
    def classify_with_advanced_rules(self, features, product1, product2):
        # Classification with advanced rule-based checks
        
        # Check for exact string match
        normalized1 = str(product1).strip().lower()
        normalized2 = str(product2).strip().lower()
        
        if normalized1 == normalized2:
            return 1, 0.999, "EXACT STRING MATCH", {
                'brand_match': True,
                'model_code_match': True, 
                'spec_match': True,
                'type_match': True,
                'size_compatibility': True,
                'color_compatibility': True,
                'attribute_compatibility': True,
                'contradictory_terms': True
            }
        
        rule_checks = self.advanced_rule_based_checks(product1, product2)
        
        failed_checks = sum(1 for check in rule_checks.values() if not check)
        failed_items = [k for k, v in rule_checks.items() if not v]
        
        # Check for semantic conflicts
        semantic_conflicts = ['color_compatibility', 'contradictory_terms', 'attribute_compatibility']
        has_semantic_conflict = any(k in failed_items for k in semantic_conflicts)
        
        if has_semantic_conflict:
            conflict_types = [k for k in failed_items if k in semantic_conflicts]
            return 0, 0.1, f"REJECTED: Semantic conflict ({', '.join(conflict_types)})", rule_checks
        
        if failed_checks >= 2:
            return 0, 0.1, f"REJECTED: Multiple rule failures ({', '.join(failed_items)})", rule_checks
        
        # Extract key ML features
        jaccard = features.get('jaccard_similarity', 0)
        numbers_exact = features.get('numbers_exact_match', 0)
        exact_match = features.get('exact_match', 0)
        
        if exact_match == 1:
            return 1, 0.999, "EXACT MATCH", rule_checks
        
        if jaccard > 0.9 and numbers_exact == 1 and all(rule_checks.values()):
            return 1, 0.95, "High Similarity + Perfect Rules", rule_checks
        
        if jaccard < 0.5 or failed_checks >= 1:
            failed_items = [k for k, v in rule_checks.items() if not v]
            return 0, 0.1, f"REJECTED: Low similarity or rule failure ({', '.join(failed_items)})", rule_checks
        
        # Use ML with rule-based adjustment
        feature_values = [features.get(fname, 0) for fname in self.feature_names]
        X = np.array([feature_values])
        
        if self.use_scaled and self.scaler:
            X = self.scaler.transform(X)
        
        ml_probability = self.model.predict_proba(X)[0, 1]
        
        rule_compliance_score = sum(rule_checks.values()) / len(rule_checks)
        adjusted_probability = ml_probability * (0.5 + 0.5 * rule_compliance_score)
        
        if adjusted_probability >= self.auto_accept_threshold:
            return 1, adjusted_probability, "ML: Auto-Accept", rule_checks
        elif adjusted_probability >= self.manual_review_threshold:
            return 1, adjusted_probability, "ML: Manual Review Required", rule_checks
        elif adjusted_probability >= self.reject_threshold:
            return 1, adjusted_probability, "ML: Low Confidence (Review)", rule_checks
        else:
            return 0, adjusted_probability, f"REJECTED: Below threshold ({adjusted_probability:.3f})", rule_checks
    
    def create_smart_blocking(self, product_names):
        # Smart blocking for efficient comparison
        print("🔍 Creating smart blocking...")
        
        blocks = defaultdict(list)
        
        for idx, name in enumerate(product_names):
            if pd.isna(name):
                continue
            
            name_clean = str(name).upper().strip()
            
            # Brand-based blocking
            if '/' in name_clean:
                brand = name_clean.split('/')[0]
            else:
                brand = name_clean.split()[0] if name_clean.split() else ""
            
            if len(brand) >= 3:
                blocks[f"brand_{brand[:8]}"].append(idx)
            
            # Model code blocking
            model_codes = self.extract_model_codes(name)
            for code in model_codes:
                blocks[f"model_{code}"].append(idx)
            
            # Power/capacity blocking
            specs = self.extract_specifications(name)
            if 'power_kw' in specs:
                power_bucket = int(specs['power_kw'])
                blocks[f"power_{power_bucket}kw"].append(idx)
            
            if 'btu' in specs:
                btu_bucket = specs['btu'] // 1000 * 1000
                blocks[f"btu_{btu_bucket}"].append(idx)
        
        # Filter to reasonable block sizes
        filtered_blocks = {}
        for block_key, indices in blocks.items():
            if 2 <= len(indices) <= 100:
                filtered_blocks[block_key] = indices
        
        # Limit blocks for large datasets
        if len(product_names) > 50000:
            max_blocks = 500
            if len(filtered_blocks) > max_blocks:
                sorted_blocks = sorted(filtered_blocks.items(), 
                                     key=lambda x: len(x[1]), reverse=True)
                filtered_blocks = dict(sorted_blocks[:max_blocks])
                print(f"   ⚠️  Large dataset: Limited to top {max_blocks} blocks")
        
        print(f"   ✅ Created {len(filtered_blocks)} smart blocks")
        return filtered_blocks
    
    def process_batch_with_explanations(self, product_names, candidate_pairs_batch, item_numbers=None):
        # Process batch with detailed explanations
        batch_results = []
        max_index = len(product_names) - 1
        
        for i, j in candidate_pairs_batch:
            if i < 0 or i > max_index or j < 0 or j > max_index:
                print(f"⚠️  WARNING: Invalid indices ({i}, {j}) for {len(product_names)} products")
                continue
                
            product1 = product_names[i]
            product2 = product_names[j]
            
            # Extract features
            if self.feature_generator:
                features = self.feature_generator.extract_advanced_features(product1, product2)
            else:
                # Fallback basic features
                features = {
                    'jaccard_similarity': len(set(product1.lower().split()) & set(product2.lower().split())) / len(set(product1.lower().split()) | set(product2.lower().split())) if product1 and product2 else 0,
                    'exact_match': 1 if product1.lower().strip() == product2.lower().strip() else 0,
                    'numbers_exact_match': 0,
                    'model_exact_match': 0
                }
            
            # Classify with advanced rules
            prediction, probability, reason, rule_checks = self.classify_with_advanced_rules(features, product1, product2)
            
            if prediction == 1:
                confidence_level = "High" if probability >= self.auto_accept_threshold else \
                                 "Review" if probability >= self.manual_review_threshold else "Low"
                
                explanation = self.create_explanation(rule_checks, features)
                
                result_row = {
                    'item_number_1': item_numbers[i] if item_numbers else f"ITEM_{i+1}",
                    'item_number_2': item_numbers[j] if item_numbers else f"ITEM_{j+1}",
                    'product_1': product1,
                    'product_2': product2,
                    'probability': probability,
                    'confidence': confidence_level,
                    'classification_reason': reason,
                    'explanation': explanation,
                    'brand_match': rule_checks.get('brand_match', True),
                    'model_code_match': rule_checks.get('model_code_match', True),
                    'spec_match': rule_checks.get('spec_match', True),
                    'type_match': rule_checks.get('type_match', True),
                    'size_compatibility': rule_checks.get('size_compatibility', True),
                    'color_compatibility': rule_checks.get('color_compatibility', True),
                    'attribute_compatibility': rule_checks.get('attribute_compatibility', True),
                    'contradictory_terms': rule_checks.get('contradictory_terms', True),
                    'product_1_idx': i,
                    'product_2_idx': j
                }
                batch_results.append(result_row)
        
        return batch_results
    
    def create_explanation(self, rule_checks, features):
        # Create human-readable explanation
        explanations = []
        
        explanations.append("✅ Brand Match" if rule_checks.get('brand_match', True) else "❌ Brand Mismatch")
        explanations.append("✅ Model Code Match" if rule_checks.get('model_code_match', True) else "❌ Model Code Mismatch")
        explanations.append("✅ Spec Match" if rule_checks.get('spec_match', True) else "❌ Spec Mismatch")
        explanations.append("✅ Type Match" if rule_checks.get('type_match', True) else "❌ Type Mismatch")
        explanations.append("✅ Size Compatible" if rule_checks.get('size_compatibility', True) else "❌ Size Incompatible")
        explanations.append("✅ Color Compatible" if rule_checks.get('color_compatibility', True) else "❌ Color Conflict")
        explanations.append("✅ Attribute Compatible" if rule_checks.get('attribute_compatibility', True) else "❌ Attribute Conflict")
        explanations.append("✅ No Contradictions" if rule_checks.get('contradictory_terms', True) else "❌ Contradictory Terms")
        
        jaccard = features.get('jaccard_similarity', 0)
        explanations.append(f" Text Similarity: {jaccard:.3f}")
        
        return " | ".join(explanations)
    
    def find_exact_duplicates(self, product_names):
        # Find exact string duplicates
        print("🔍 Checking for exact duplicates first...")
        
        exact_pairs = []
        seen_products = {}
        
        for idx, name in enumerate(product_names):
            if pd.isna(name):
                continue
                
            normalized = str(name).strip().lower()
            
            if normalized in seen_products:
                for prev_idx in seen_products[normalized]:
                    exact_pairs.append((prev_idx, idx))
                seen_products[normalized].append(idx)
            else:
                seen_products[normalized] = [idx]
        
        print(f"   ✅ Found {len(exact_pairs)} exact duplicate pairs")
        return exact_pairs
    
    def deduplicate_improved(self, product_names, output_path="AI_Results.csv", item_numbers=None):
        # Main function to find all duplicates in the product list
        print(f"\n STARTING AI DUPLICATE DETECTION FOR {len(product_names):,} PRODUCTS")
        print("=" * 60)
        
        start_time = time.time()
        
        # Step 1: Find exact duplicates
        print("🔍 Step 1: Looking for exact duplicates...")
        exact_pairs = self.find_exact_duplicates(product_names)
        
        # Step 2: Group similar products for efficient comparison
        print(" Step 2: Grouping similar products for efficient comparison...")
        blocks = self.create_smart_blocking(product_names)
        candidate_pairs = set()
        
        for block_key, indices in blocks.items():
            for i, j in combinations(indices, 2):
                if i < j:
                    candidate_pairs.add((i, j))
        
        # Step 3: Combine exact matches with smart comparison pairs
        all_candidate_pairs = set(exact_pairs) | candidate_pairs
        candidate_pairs = list(all_candidate_pairs)
        
        # Memory protection for large datasets
        max_pairs = 1000000
        if len(candidate_pairs) > max_pairs:
            print(f"   ⚠️  Large dataset: Limiting to {max_pairs:,} pairs (from {len(candidate_pairs):,})")
            candidate_pairs = list(exact_pairs) + list(candidate_pairs)[len(exact_pairs):max_pairs]
        
        print(f"🔗 Generated {len(candidate_pairs):,} total product pairs to compare")
        print(f"    {len(exact_pairs)} exact matches + {len(candidate_pairs) - len(exact_pairs)} smart pairs")
        
        if not candidate_pairs:
            print("❌ No candidate pairs generated!")
            return pd.DataFrame()
        
        # Process in batches
        all_results = []
        total_batches = (len(candidate_pairs) + self.batch_size - 1) // self.batch_size
        
        print(f" Processing {len(candidate_pairs):,} pairs in {total_batches} batches...")
        
        for batch_idx in range(0, len(candidate_pairs), self.batch_size):
            batch_end = min(batch_idx + self.batch_size, len(candidate_pairs))
            batch_pairs = candidate_pairs[batch_idx:batch_end]
            
            batch_results = self.process_batch_with_explanations(product_names, batch_pairs, item_numbers)
            all_results.extend(batch_results)
            
            current_batch = batch_idx // self.batch_size + 1
            progress_interval = 10 if len(candidate_pairs) > 50000 else 20
            
            if current_batch % progress_interval == 0:
                processed_pairs = min(batch_idx + self.batch_size, len(candidate_pairs))
                print(f"   ✅ Processed batch {current_batch}/{total_batches} ({processed_pairs:,}/{len(candidate_pairs):,} pairs)")
        
        # Create results DataFrame
        if all_results:
            results_df = pd.DataFrame(all_results)
            results_df = results_df.sort_values('probability', ascending=False)
        else:
            results_df = pd.DataFrame()
        
        # Save results
        if not results_df.empty:
            results_df.to_csv(output_path, index=False)
        
        # Performance summary
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"\n IMPROVED DEDUPLICATION COMPLETE!")
        print(f"     Processing Time: {processing_time:.1f} seconds")
        print(f"     Duplicate Pairs Found: {len(results_df)}")
        
        if not results_df.empty:
            auto_accept = len(results_df[results_df['confidence'] == 'High'])
            manual_review = len(results_df[results_df['confidence'] == 'Review'])
            low_conf = len(results_df[results_df['confidence'] == 'Low'])
            
            print(f"\n IMPROVED RESULTS:")
            print(f"   ✅ Auto-Accept: {auto_accept} pairs ({auto_accept/len(results_df)*100:.1f}%)")
            print(f"    Manual Review: {manual_review} pairs ({manual_review/len(results_df)*100:.1f}%)")
            print(f"    Low Confidence: {low_conf} pairs ({low_conf/len(results_df)*100:.1f}%)")
            
            print(f"\n Results saved to: {output_path}")
            print(f" Now includes detailed explanations for each match!")
        
        return results_df

def main():
    # Test improved pipeline
    print(" IMPROVED ULTRA-PRECISE DEDUPLICATION TEST")
    print("=" * 60)
    
    pipeline = ImprovedUltraPrecisePipeline()
    
    try:
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        df = None
        
        for encoding in encodings:
            try:
                df = pd.read_csv("Product Master Data_Test_Duplicate_01_07_2025.csv", encoding=encoding)
                print(f"   ✅ Successfully loaded with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        if df is None:
            print("❌ Could not read file")
            return
        
        product_names = df['Product name'].dropna().tolist()
        sample_size = 2000
        sample_products = product_names[:sample_size]
        
        print(f"    Testing with {len(sample_products):,} products")
        
        results = pipeline.deduplicate_improved(
            sample_products, 
            "improved_ultra_precise_results.csv"
        )
        
        print(f"\n IMPROVED TEST COMPLETE!")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()