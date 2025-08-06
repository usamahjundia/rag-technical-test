import re
import fitz  # PyMuPDF
from typing import List, Dict, Tuple

class PDFTextCleaner:
    def __init__(self):
        self.patterns = {
            # Remove excessive whitespace but preserve structure
            'excess_spaces': r'[ \t]{2,}',
            'excess_newlines': r'\n{3,}',
            
            # Fix broken words (word-hyphen-newline-word)
            'broken_words': r'(\w+)-\s*\n\s*(\w+)',
            
            # Join lines that are clearly continuations
            'line_continuation': r'(?<=[a-z,])\n(?=[a-z])',
            
            # Fix bullet points and numbering
            'bullet_fix': r'\n\s*([•·▪▫‣⁃]|\d+\.|\w+\))\s*',
            
            # Headers (all caps or title case on separate lines)
            'headers': r'\n\s*([A-Z][A-Z\s]{5,}|[A-Z][a-z\s]+:)\s*\n',
        }
    
    def extract_text_with_layout(self, pdf_path: str) -> str:
        """Extract text while preserving as much layout as possible"""
        doc = fitz.open(pdf_path)
        full_text = ""
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            
            # Get text blocks with positioning info
            blocks = page.get_text("dict")
            
            # Sort blocks by position (top to bottom, left to right)
            text_blocks = []
            for block in blocks["blocks"]:
                if "lines" in block:
                    block_text = ""
                    for line in block["lines"]:
                        line_text = ""
                        for span in line["spans"]:
                            line_text += span["text"]
                        if line_text.strip():
                            block_text += line_text + "\n"
                    
                    if block_text.strip():
                        text_blocks.append({
                            'text': block_text,
                            'bbox': block['bbox']
                        })
            
            # Sort by y-coordinate (top to bottom)
            text_blocks.sort(key=lambda x: x['bbox'][1])
            
            # Combine blocks with appropriate spacing
            for i, block in enumerate(text_blocks):
                full_text += block['text']
                
                # Add extra spacing between blocks if they're far apart
                if i < len(text_blocks) - 1:
                    y_gap = text_blocks[i + 1]['bbox'][1] - block['bbox'][3]
                    if y_gap > 20:  # Threshold for paragraph break
                        full_text += "\n"
            
            full_text += "\n\n"  # Page break
        
        doc.close()
        return full_text
    
    def clean_text(self, text: str) -> str:
        """Apply comprehensive text cleaning"""
        
        # Fix broken words first
        text = re.sub(self.patterns['broken_words'], r'\1\2', text)
        
        # Join continuation lines
        text = re.sub(self.patterns['line_continuation'], ' ', text)
        
        # Fix bullet points
        text = re.sub(self.patterns['bullet_fix'], r'\n\1 ', text)
        
        # Clean up excessive whitespace
        text = re.sub(self.patterns['excess_spaces'], ' ', text)
        text = re.sub(self.patterns['excess_newlines'], '\n\n', text)
        
        # Ensure headers are properly formatted
        text = re.sub(self.patterns['headers'], r'\n\n\1\n', text)
        
        return text.strip()
    
    def identify_structure_elements(self, text: str) -> List[Dict]:
        """Identify different structural elements for better chunking"""
        lines = text.split('\n')
        elements = []
        current_section = ""
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Detect headers (various patterns)
            if (re.match(r'^[IVX]+\.\s+', line) or  # Roman numerals
                re.match(r'^\d+\.\s+[A-Z]', line) or  # Numbered sections
                line.isupper() and len(line) > 5 or  # All caps
                re.match(r'^[A-Z][^.!?]*:$', line)):  # Title case ending with colon
                
                elements.append({
                    'type': 'header',
                    'content': line,
                    'level': self._determine_header_level(line)
                })
                current_section = line
            
            # Detect lists
            elif (re.match(r'^[•·▪▫‣⁃]\s+', line) or
                  re.match(r'^\d+\.\s+', line) or
                  re.match(r'^[a-z]\)\s+', line)):
                
                elements.append({
                    'type': 'list_item',
                    'content': line,
                    'section': current_section
                })
            
            # Regular paragraph text
            else:
                elements.append({
                    'type': 'paragraph',
                    'content': line,
                    'section': current_section
                })
        
        return elements
    
    def _determine_header_level(self, header: str) -> int:
        """Determine header hierarchy level"""
        if re.match(r'^[IVX]+\.\s+', header):
            return 1
        elif re.match(r'^\d+\.\s+', header):
            return 2
        elif header.isupper():
            return 1
        else:
            return 3
    
    def chunk_by_structure(self, elements: List[Dict], max_chunk_size: int = 1000) -> List[Dict]:
        """Create semantic chunks based on document structure"""
        chunks = []
        current_chunk = []
        current_size = 0
        current_section = ""
        
        for element in elements:
            # Start new chunk on major headers
            if element['type'] == 'header' and element['level'] <= 2:
                if current_chunk:
                    chunks.append({
                        'content': '\n'.join([e['content'] for e in current_chunk]),
                        'section': current_section,
                        'type': 'section'
                    })
                    current_chunk = []
                    current_size = 0
                current_section = element['content']
            
            element_size = len(element['content'])
            
            # Split if chunk gets too large
            if current_size + element_size > max_chunk_size and current_chunk:
                chunks.append({
                    'content': '\n'.join([e['content'] for e in current_chunk]),
                    'section': current_section,
                    'type': 'section'
                })
                current_chunk = []
                current_size = 0
            
            current_chunk.append(element)
            current_size += element_size
        
        # Add final chunk
        if current_chunk:
            chunks.append({
                'content': '\n'.join([e['content'] for e in current_chunk]),
                'section': current_section,
                'type': 'section'
            })
        
        return chunks
    
    def process_pdf(self, pdf_path: str, max_chunk_size: int = 1000) -> List[Dict]:
        """Complete pipeline: extract, clean, structure, and chunk"""
        print("Extracting text with layout preservation...")
        raw_text = self.extract_text_with_layout(pdf_path)
        
        print("Cleaning text...")
        clean_text = self.clean_text(raw_text)
        
        print("Identifying structure elements...")
        elements = self.identify_structure_elements(clean_text)
        
        print("Creating semantic chunks...")
        chunks = self.chunk_by_structure(elements, max_chunk_size)
        
        return chunks

docpath = "docs/rules_doc.pdf"
cleaner = PDFTextCleaner()
chunks = cleaner.process_pdf(docpath, max_chunk_size=800)

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ({chunk['type']}) ---")
    print(f"Section: {chunk['section']}")
    print(f"Content: {chunk['content'][:200]}...")

with open("docs/processed_document.md", "w", encoding="utf-8") as f:
    current_section = ""
    for chunk in chunks:
        if chunk['section'] != current_section:
            f.write(f"\n# {chunk['section']}\n\n")
            current_section = chunk['section']
        f.write(chunk['content'] + "\n\n")