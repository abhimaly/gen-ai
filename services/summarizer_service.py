"""
Advanced Summarization Service with RAG (Retrieval-Augmented Generation).
Supports multiple summarization styles and outputs structured results.
"""

import json
from typing import Optional, Dict, Any
from openai import OpenAI
from services.rag_service import RAGService


class AdvancedSummarizer:
    """
    Advanced document summarization with RAG.
    Intelligently chunks documents, scores importance, and generates context-aware summaries.
    """
    
    def __init__(self, api_key: str):
        """
        Initialize summarizer.
        
        Args:
            api_key: OpenAI API key
        """
        self.client = OpenAI(api_key=api_key)
        self.rag = RAGService()
    
    def summarize_with_rag(
        self,
        text: str,
        model: str,
        summary_style: str = "balanced",
        max_chars: int = 12000,
        temperature: float = 0.2,
        system_prompt: Optional[str] = None,
        user_prompt_template: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform RAG-enhanced summarization of document.
        
        Args:
            text: Document text to summarize
            model: OpenAI model name
            summary_style: One of: balanced, executive, technical, academic, bullets, detailed, structured
            max_chars: Maximum characters from document to use
            temperature: LLM temperature (0.0-1.0)
            system_prompt: Custom system prompt (overrides style-based prompt)
            user_prompt_template: Custom user prompt template
            
        Returns:
            Dictionary with: summary, key_points, entities, style, rag_used, etc.
        """
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            return {
                "summary": "No extractable text found in the document.",
                "key_points": [],
                "entities": {},
                "style": summary_style,
                "rag_used": False,
                "document_type": "unknown"
            }
        
        # Trim to max characters first
        trimmed_text = cleaned_text[:max_chars]
        
        # RAG: Extract entities and key chunks
        entities = self.rag.extract_entities(trimmed_text)
        document_type = self.rag.infer_document_type(trimmed_text)
        
        # Chunk and score by importance
        chunks = self.rag.chunk_document(trimmed_text, chunk_size=300, overlap=50)
        if not chunks:
            return {
                "summary": "Could not process document text.",
                "key_points": [],
                "entities": entities,
                "style": summary_style,
                "rag_used": False,
                "document_type": document_type
            }
        
        # Get top-K important chunks
        top_chunks = self.rag.score_chunks_by_importance(chunks, num_top_k=5)
        rag_context = "\n\n".join([chunk for chunk, _ in top_chunks])
        
        # Select prompts based on style
        prompts = self._get_prompts_by_style(summary_style)
        system_message = system_prompt or prompts["system"]
        user_template = user_prompt_template or prompts["user"]
        
        # Build user message with document context
        user_message = user_template.format(
            document_type=document_type,
            content=rag_context,
            full_text=trimmed_text if summary_style == "detailed" else rag_context
        )
        
        # Call OpenAI API
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                response_format={"type": "json_object"} if summary_style == "structured" else None
            )
            
            summary_text = response.choices[0].message.content.strip()
        except Exception as e:
            return {
                "summary": f"Error generating summary: {str(e)}",
                "key_points": [],
                "entities": entities,
                "style": summary_style,
                "rag_used": True,
                "document_type": document_type,
                "error": str(e)
            }
        
        # Parse and structure output
        if summary_style == "structured":
            try:
                result = json.loads(summary_text)
                result["entities"] = entities
                result["rag_used"] = True
                result["document_type"] = document_type
                result["chunks_used"] = len(top_chunks)
                result["total_chunks"] = len(chunks)
                return result
            except json.JSONDecodeError:
                # If JSON parsing fails, return as text
                pass
        
        # Extract key points from summary
        key_points = self._extract_key_points(summary_text)
        
        return {
            "summary": summary_text,
            "key_points": key_points,
            "entities": entities,
            "style": summary_style,
            "rag_used": True,
            "document_type": document_type,
            "chunks_used": len(top_chunks),
            "total_chunks": len(chunks)
        }
    
    def _get_prompts_by_style(self, style: str) -> Dict[str, str]:
        """
        Get system and user prompts based on summarization style.
        
        Args:
            style: Summary style identifier
            
        Returns:
            Dictionary with 'system' and 'user' prompt templates
        """
        
        styles = {
            "executive": {
                "system": """You are an expert business analyst and executive strategist.
Summarize documents for C-suite decision-makers and business leaders.
Focus on: strategic implications, business impact, financial consequences, risks, 
action items, and key metrics that matter for decision-making.
Be direct, concise, and highlight the bottom line.
Assume the reader is very busy and needs actionable insights.""",
                "user": """Summarize this {document_type} for executives.
Focus on:
1. Strategic Impact - What does this mean for the business?
2. Financial Implications - Any costs, savings, or revenue impact?
3. Risks & Opportunities - What could go wrong or right?
4. Action Items - What needs to be done?
5. Key Metrics - Any numbers/targets that matter?

Key content:
{content}

Format: Start with 1-2 sentence headline, then bullet points of critical information. 
Keep it under 200 words."""
            },
            
            "technical": {
                "system": """You are a senior technical architect and systems engineer.
Summarize technical documents for engineering teams and technical leaders.
Focus on: system architecture, technologies used, technical trade-offs, performance 
considerations, security implications, and implementation details.
Use technical terminology appropriately; assume solid systems knowledge in your audience.
Highlight technical decisions and their rationale.""",
                "user": """Summarize this technical {document_type}.
Highlight:
1. Architecture & Design - System design decisions and patterns used
2. Technology Stack - Key technologies, languages, frameworks
3. Trade-offs - What was chosen and why? What was rejected?
4. Performance & Scalability - How does this scale?
5. Security & Risks - Any security or operational concerns?
6. Implementation Notes - Key technical details

Technical content:
{content}

Format: Technical summary using appropriate terminology. Include specific tech names 
and trade-offs discussed. Maximum 250 words."""
            },
            
            "academic": {
                "system": """You are an academic researcher and scholar.
Summarize research and scholarly documents for literature reviews and academic audiences.
Focus on: research question, methodology, key findings, limitations of the study, 
and implications for future research.
Use academic language; cite specific methodologies and results when mentioned.
Be precise and scholarly in tone.""",
                "user": """Summarize this research {document_type} for academic purposes.
Include:
1. Research Question/Objective - What problem is being addressed?
2. Methodology - How was the research conducted? (2-3 sentences)
3. Key Findings - What were the main results? (3-5 points)
4. Limitations - What are the study limitations?
5. Implications - What do these findings mean for the field?
6. Future Work - Any directions for future research?

Research content:
{content}

Format: Academic summary with proper terminology. Maximum 300 words."""
            },
            
            "bullets": {
                "system": """Extract and format the most important information as concise bullet points.
Each point should be 1-2 sentences maximum.
Focus on actionable, essential information.
Use clear, direct language that anyone can understand.""",
                "user": """Extract 6-8 key points from this {document_type}.
Format: Markdown bullet list with clear, concise points.
Focus on: Main ideas, critical information, and what someone absolutely must know.

Content:
{content}

Return ONLY the bullet list, with each point being 1-2 sentences."""
            },
            
            "detailed": {
                "system": """Provide comprehensive, detailed summaries of documents.
Include context, examples, and nuance where relevant.
Write for someone who wants thorough understanding, not just headlines.
Organize information logically with clear sections.""",
                "user": """Provide a detailed summary of this {document_type}.
Cover:
1. Overview - What is this document about?
2. Main Sections - Key topics/sections and their content
3. Important Details - Critical information and examples
4. Analysis - What's the significance or implications?
5. Conclusions - What's the takeaway?

Full content:
{full_text}

Format: Organized summary with clear sections. Maximum 400 words."""
            },
            
            "structured": {
                "system": """Analyze and structure information from documents.
Return ONLY valid JSON (no markdown, no code blocks).
Include comprehensive fields: summary, key_points, main_topics, sentiment, 
confidence_score (0-1), and document_metadata.
Be precise and systematic.""",
                "user": """Analyze this {document_type} and return JSON with these fields:
- summary: 2-3 sentence overview
- key_points: array of 5-8 critical points (strings)
- main_topics: array of 3-5 main subject areas
- sentiment: string - positive/neutral/negative/mixed
- confidence_score: number between 0 and 1 indicating confidence in the summary
- document_type: what type of document is this?
- has_action_items: boolean - are there action items?
- estimated_read_time: string - "X minutes"

Content:
{content}

Return ONLY valid JSON, no markdown or code blocks."""
            },
            
            "balanced": {  # Default
                "system": """Summarize documents clearly and accurately.
Balance brevity with completeness.
Focus on: main points, document purpose, notable details, and conclusions.
Write for a general audience with moderate knowledge of the subject.""",
                "user": """Summarize this {document_type}.
Focus on:
1. What is the main purpose of this document?
2. What are the key points or findings?
3. What are important details or examples?
4. What are the conclusions or recommendations?

Key content:
{content}

Provide 5-10 sentences covering the main themes and conclusions."""
            }
        }
        
        return styles.get(style, styles["balanced"])
    
    def _extract_key_points(self, text: str, max_points: int = 8) -> list:
        """
        Extract key points from summary text.
        Looks for bullet points, numbered lists, or significant sentences.
        
        Args:
            text: Summary text
            max_points: Maximum number of key points to extract
            
        Returns:
            List of key point strings
        """
        lines = text.split('\n')
        key_points = []
        
        for line in lines:
            line = line.strip()
            # Look for bullet points, dashes, or numbered items
            if line and (line[0] in '-•*' or (len(line) > 1 and line[0].isdigit() and line[1] == '.')):
                # Remove the bullet/number prefix
                clean_point = line.lstrip('-•* 0123456789.')
                if len(clean_point) > 10:  # Skip very short lines
                    key_points.append(clean_point)
        
        # If no bullet points found, split by sentences and take first few
        if not key_points:
            sentences = [s.strip() for s in text.split('.') if s.strip() and len(s.split()) > 5]
            key_points = sentences[:max_points]
        
        return key_points[:max_points]


# Backward compatible function for existing code
def summarize_text(text: str, api_key: str, model: str, max_chars: int = 12000) -> str:
    """
    Original function signature for backward compatibility.
    Uses RAG-enhanced balanced style summarization.
    
    Args:
        text: Document text
        api_key: OpenAI API key
        model: Model name
        max_chars: Max characters to use
        
    Returns:
        Summary text
    """
    summarizer = AdvancedSummarizer(api_key)
    result = summarizer.summarize_with_rag(
        text=text,
        model=model,
        summary_style="balanced",
        max_chars=max_chars,
        temperature=0.2
    )
    return result.get("summary", "Summary could not be generated.")
