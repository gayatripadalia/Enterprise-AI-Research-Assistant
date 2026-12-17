export type ProcessingStatus = "PENDING" | "PROCESSING" | "PROCESSED" | "FAILED";
export type SearchMode = "keyword" | "semantic" | "hybrid";

export interface User {
  id: string;
  name: string;
  email: string;
  created_at: string;
  last_login_at: string | null;
  is_guest: boolean;
}

export interface AuthResponse {
  access_token: string;
  token_type: "bearer";
  expires_at: string;
  user: User;
}

export interface DocumentRecord {
  id: string;
  name: string;
  uploaded_at: string;
  size_bytes: number;
  total_pages: number;
  total_chunks: number;
  status: ProcessingStatus;
  category: string | null;
  category_confidence: number | null;
  classifier_provider: string | null;
  error_message: string | null;
}

export interface Citation {
  document_id: string;
  document_name: string;
  page_number: number;
}

export interface RetrievedContext {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number;
  text: string;
  score: number;
}

export interface QuestionResponse {
  session_id: string;
  answer: string;
  citations: Citation[];
  retrieved_context: RetrievedContext[];
  confidence_score: number;
}

export interface SearchResult extends RetrievedContext {
  semantic_score: number;
  keyword_score: number;
}

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  results: SearchResult[];
}

export interface SummaryResponse {
  document_id: string;
  document_name: string;
  provider: string;
  executive_summary: string;
  technical_summary: string;
  bullet_points: string[];
  key_takeaways: string[];
}

export interface ComparisonResponse {
  document_ids: string[];
  focus: string | null;
  provider: string;
  comparison: string;
  citations: Citation[];
}

export interface ClassificationResponse {
  category: string;
  confidence: number;
  provider: string;
}

export interface AnalyticsResponse {
  total_documents: number;
  processed_documents: number;
  processing_documents: number;
  failed_documents: number;
  total_chunks: number;
  total_embeddings: number;
  total_questions: number;
  answered_questions: number;
  category_distribution: Array<{ category: string; count: number }>;
  top_queried_documents: Array<{
    id: string;
    name: string;
    query_count: number;
  }>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  contexts?: RetrievedContext[];
  confidence?: number;
}
