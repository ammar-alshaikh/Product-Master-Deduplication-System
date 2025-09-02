# Feature Extraction System - Converts product names into AI-readable features

import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class OptimalTrainingDataGenerator:
    
    def __init__(self):
        # Manufacturing-specific patterns and dictionaries
        self.size_patterns = [
            r'(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*(?:x\s*(\d+(?:\.\d+)?))?\s*(mm|cm|m|inch|in|ft)',
            r'(\d+(?:\.\d+)?)\s*(mm|cm|m|inch|in|ft)',
            r'd(\d+(?:\.\d+)?)\s*(mm|cm|m)',
            r'(\d+(?:\.\d+)?)\s*["\']',
        ]
        
        self.unit_conversions = {
            'mm': 1, 'millimeter': 1, 'millimeters': 1,
            'cm': 10, 'centimeter': 10, 'centimeters': 10,
            'm': 1000, 'meter': 1000, 'meters': 1000,
            'inch': 25.4, 'in': 25.4, 'inches': 25.4,
            'ft': 304.8, 'feet': 304.8, 'foot': 304.8,
            '"': 25.4, "'": 25.4
        }
        
        # Manufacturing abbreviations dictionary
        self.abbreviations = {
            'alu': 'aluminum', 'alum': 'aluminum',
            'ss': 'stainless steel', 'stainless': 'stainless steel',
            'galv': 'galvanized', 'galvanized': 'galvanized',
            'pvc': 'polyvinyl chloride',
            'abs': 'acrylonitrile butadiene styrene',
            'hdpe': 'high density polyethylene',
            'ldpe': 'low density polyethylene',
            'pp': 'polypropylene',
            'pc': 'polycarbonate',
            'gaskt': 'gasket', 'gaskts': 'gaskets',
            'thr': 'thread', 'thrd': 'thread',
            'conn': 'connector', 'connect': 'connector',
            'adpt': 'adapter', 'adapt': 'adapter',
            'reg': 'regular', 'std': 'standard',
            'hvy': 'heavy', 'heavy duty': 'heavy duty',
            'lt': 'light', 'light duty': 'light duty',
            'temp': 'temperature', 'pres': 'pressure',
            'max': 'maximum', 'min': 'minimum',
            'dia': 'diameter', 'diam': 'diameter', 'd': 'diameter',
            'len': 'length', 'lng': 'length', 'l': 'length',
            'wid': 'width', 'w': 'width',
            'hgt': 'height', 'ht': 'height', 'h': 'height',
            'thk': 'thickness', 'thick': 'thickness',
            'qty': 'quantity', 'pcs': 'pieces', 'pc': 'piece',
            'pkg': 'package', 'pkt': 'packet',
            'blk': 'black', 'wht': 'white', 'red': 'red',
            'blu': 'blue', 'grn': 'green', 'yel': 'yellow',
            'clr': 'clear', 'nat': 'natural',
        }
        
        # Material keywords
        self.materials = [
            'aluminum', 'steel', 'stainless', 'plastic', 'rubber', 'copper',
            'brass', 'bronze', 'titanium', 'carbon', 'ceramic', 'glass',
            'wood', 'leather', 'fabric', 'silicone', 'vinyl', 'pvc',
            'abs', 'hdpe', 'ldpe', 'polypropylene', 'polycarbonate'
        ]
        
        # Color keywords
        self.colors = [
            'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange',
            'purple', 'pink', 'brown', 'gray', 'grey', 'silver', 'gold',
            'clear', 'transparent', 'natural', 'beige', 'tan'
        ]
        
        # Type keywords (manufacturing context)
        self.types = [
            'gasket', 'seal', 'ring', 'bearing', 'bolt', 'screw', 'nut',
            'washer', 'spring', 'clip', 'clamp', 'connector', 'adapter',
            'fitting', 'valve', 'pump', 'motor', 'switch', 'sensor',
            'filter', 'hose', 'tube', 'pipe', 'cable', 'wire', 'fuse',
            'relay', 'bracket', 'mount', 'plate', 'cover', 'guard'
        ]
    
    def normalize_text(self, text):
        # Enhanced text normalization for manufacturing products
        if pd.isna(text):
            return ""
        
        text = str(text).lower().strip()
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\-\./\(\)]', ' ', text)
        
        # Normalize spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Expand abbreviations
        words = text.split()
        expanded_words = []
        for word in words:
            expanded_words.append(self.abbreviations.get(word, word))
        
        return ' '.join(expanded_words)
    
    def extract_dimensions(self, text):
        # Extract and normalize dimensions
        dimensions = []
        
        for pattern in self.size_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if isinstance(match, tuple):
                    dims = [float(x) for x in match[:-1] if x]
                    unit = match[-1]
                    # Convert to mm
                    conversion = self.unit_conversions.get(unit, 1)
                    normalized_dims = [d * conversion for d in dims]
                    dimensions.extend(normalized_dims)
        
        return sorted(dimensions) if dimensions else []
    
    def extract_advanced_features(self, product1, product2):
        # Extract comprehensive feature set for AI classification
        
        # Normalize both products
        p1_norm = self.normalize_text(product1)
        p2_norm = self.normalize_text(product2)
        
        # Get word sets
        words1 = set(p1_norm.split())
        words2 = set(p2_norm.split())
        
        features = {}
        
        # Similarity features
        union = words1.union(words2)
        intersection = words1.intersection(words2)
        features['jaccard_similarity'] = len(intersection) / len(union) if union else 0
        
        # Cosine similarity (word frequency based)
        all_words = list(union)
        vec1 = [1 if word in words1 else 0 for word in all_words]
        vec2 = [1 if word in words2 else 0 for word in all_words]
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        features['cosine_similarity'] = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
        
        # Overlap coefficient
        features['overlap_coefficient'] = len(intersection) / min(len(words1), len(words2)) if min(len(words1), len(words2)) > 0 else 0
        
        # Exact matching features
        features['exact_match'] = 1 if p1_norm == p2_norm else 0
        features['substring_match'] = 1 if (p1_norm in p2_norm) or (p2_norm in p1_norm) else 0
        
        # Structural features
        features['length_ratio'] = min(len(p1_norm), len(p2_norm)) / max(len(p1_norm), len(p2_norm)) if max(len(p1_norm), len(p2_norm)) > 0 else 1
        features['word_count_diff'] = abs(len(words1) - len(words2))
        features['char_count_diff'] = abs(len(p1_norm) - len(p2_norm))
        
        # Semantic features
        # Brand matching (first word heuristic)
        first_words_match = p1_norm.split()[0] == p2_norm.split()[0] if p1_norm.split() and p2_norm.split() else False
        features['brand_match'] = 1 if first_words_match else 0
        
        # Material matching
        materials1 = set(word for word in words1 if any(mat in word for mat in self.materials))
        materials2 = set(word for word in words2 if any(mat in word for mat in self.materials))
        features['material_match'] = 1 if materials1.intersection(materials2) else 0
        features['material_count_match'] = 1 if len(materials1) == len(materials2) else 0
        
        # Color matching
        colors1 = set(word for word in words1 if word in self.colors)
        colors2 = set(word for word in words2 if word in self.colors)
        features['color_match'] = 1 if colors1.intersection(colors2) else 0
        features['color_exact_match'] = 1 if colors1 == colors2 else 0
        
        # Type matching
        types1 = set(word for word in words1 if word in self.types)
        types2 = set(word for word in words2 if word in self.types)
        features['type_match'] = 1 if types1.intersection(types2) else 0
        features['type_exact_match'] = 1 if types1 == types2 else 0
        
        # Dimensional features
        dims1 = self.extract_dimensions(product1)
        dims2 = self.extract_dimensions(product2)
        
        features['has_dimensions'] = 1 if dims1 or dims2 else 0
        features['dimension_count_match'] = 1 if len(dims1) == len(dims2) else 0
        
        if dims1 and dims2:
            # Exact dimension match
            features['dimension_exact_match'] = 1 if dims1 == dims2 else 0
            
            # Dimension similarity (allowing small tolerance)
            dim_similarities = []
            for d1, d2 in zip(sorted(dims1), sorted(dims2)):
                if max(d1, d2) > 0:
                    sim = min(d1, d2) / max(d1, d2)
                    dim_similarities.append(sim)
            features['dimension_similarity'] = np.mean(dim_similarities) if dim_similarities else 0
            features['dimension_tolerance_match'] = 1 if all(abs(d1 - d2) <= max(d1, d2) * 0.05 for d1, d2 in zip(sorted(dims1), sorted(dims2))) else 0
        else:
            features['dimension_exact_match'] = 0
            features['dimension_similarity'] = 0
            features['dimension_tolerance_match'] = 0
        
        # Numeric features
        # Extract all numbers
        numbers1 = re.findall(r'\d+(?:\.\d+)?', product1)
        numbers2 = re.findall(r'\d+(?:\.\d+)?', product2)
        
        numbers1 = [float(n) for n in numbers1]
        numbers2 = [float(n) for n in numbers2]
        
        features['number_count_match'] = 1 if len(numbers1) == len(numbers2) else 0
        features['numbers_exact_match'] = 1 if sorted(numbers1) == sorted(numbers2) else 0
        
        # Model/code features
        # Extract potential model numbers (alphanumeric sequences)
        models1 = re.findall(r'[a-z]*\d+[a-z0-9]*', p1_norm)
        models2 = re.findall(r'[a-z]*\d+[a-z0-9]*', p2_norm)
        
        features['model_count_match'] = 1 if len(models1) == len(models2) else 0
        features['model_exact_match'] = 1 if set(models1) == set(models2) else 0
        features['model_partial_match'] = 1 if set(models1).intersection(set(models2)) else 0
        
        # Sequence features
        # Check if one is a reordered version of the other
        features['word_order_similarity'] = self._sequence_similarity(p1_norm.split(), p2_norm.split())
        
        return features
    
    def _sequence_similarity(self, seq1, seq2):
        # Calculate similarity considering word order
        if not seq1 or not seq2:
            return 0
        
        # Longest common subsequence
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        lcs_length = dp[m][n]
        return 2 * lcs_length / (len(seq1) + len(seq2))