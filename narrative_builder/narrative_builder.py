#!/usr/bin/env python3
"""
Narrative Builder from News Dataset
Kautilya ML Talent Challenge - Task 2
Fixed and improved version.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
from collections import defaultdict, Counter
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("Installing required packages...")
    import os
    os.system("pip install sentence-transformers scikit-learn --quiet")
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import cosine_similarity


class NewsArticle:
    """Represents a news article"""
    def __init__(self, data: Dict):
        self.id = data.get('id', '')
        self.headline = data.get('headline', '') or ''
        self.content = data.get('content', '') or ''
        self.date = data.get('date', '') or ''
        self.url = data.get('url', '')
        self.source = data.get('source', '')
        self.source_rating = data.get('source_rating', 0)
        self.author = data.get('author', '')
        self.category = data.get('category', '')

        # Parse date into datetime for sorting; keep original string in `date`
        self.datetime = self._parse_date(self.date)

    def _parse_date(self, date_str: str) -> datetime:
        """Parse date from several common formats; fallback to datetime.min."""
        if not date_str:
            return datetime.min

        # Pre-clean: strip timezone suffix like .000Z and trim spaces
        s = date_str.strip().split('.')[0]
        formats = [
            '%Y-%m-%d',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%dT%H:%M:%SZ',
            '%d-%m-%Y',
            '%m/%d/%Y',
            '%Y/%m/%d',
        ]
        for fmt in formats:
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                continue
        # Try ISO parse fallback
        try:
            return datetime.fromisoformat(s)
        except Exception:
            return datetime.min

    def to_dict(self) -> Dict:
        """Convert to dictionary - keep original date string for human readability."""
        return {
            'id': self.id,
            'headline': self.headline,
            'date': self.date,
            'url': self.url,
            'source': self.source,
            'author': self.author,
            'category': self.category
        }


class NarrativeBuilder:
    """Build narratives from news articles"""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.articles: List[NewsArticle] = []
        # embeddings aligned with self.articles order when available
        self.embeddings = None

    def load_dataset(self, filepath: str, min_rating: float = 8.0):
        """Load and filter news dataset"""
        print(f"Loading dataset from {filepath}...")
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            # Try JSONL (one JSON per line)
            print("Regular JSON load failed; trying JSONL format...")
            data = []
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data.append(json.loads(line))
                    except Exception:
                        continue
            print(f"Loaded {len(data)} records from JSONL")

        # Normalize to list of dicts
        if isinstance(data, dict):
            if 'articles' in data:
                data = data['articles']
            elif 'data' in data:
                data = data['data']
            else:
                # pick first list value if present
                for v in data.values():
                    if isinstance(v, list):
                        data = v
                        break

        if not isinstance(data, list):
            raise ValueError(f"Expected list of articles, got {type(data)}")

        filtered: List[NewsArticle] = []
        for article in data:
            if isinstance(article, str):
                try:
                    article = json.loads(article)
                except Exception:
                    continue
            if not isinstance(article, dict):
                continue

            source_rating = article.get('source_rating', 0)
            if isinstance(source_rating, str):
                try:
                    source_rating = float(source_rating)
                except Exception:
                    source_rating = 0.0

            if source_rating >= float(min_rating):
                filtered.append(NewsArticle(article))

        self.articles = filtered
        # Reset embeddings because articles changed
        self.embeddings = None
        print(f"Loaded {len(self.articles)} articles with source_rating >= {min_rating}")

    def _ensure_article_embeddings(self, texts: List[str] = None, force: bool = False):
        """
        Ensure self.embeddings is filled for self.articles.
        If texts provided, encode those; else encode headline+content snippets.
        """
        if self.embeddings is not None and not force:
            return

        if texts is None:
            texts = [f"{a.headline}. {a.content[:500]}" for a in self.articles]
        if not texts:
            self.embeddings = np.array([])
            return
        print("Computing article embeddings (this may take a while for large sets)...")
        self.embeddings = self.model.encode(texts, show_progress_bar=True)

    def filter_relevant_articles(self, topic: str, threshold: float = 0.1):
        """Filter articles relevant to topic using semantic similarity (improved)."""
        print(f"Filtering articles relevant to: {topic} (threshold={threshold})")

        # Expand topic for better recall
        expanded_topic = (
            f"{topic}. politics, government, elections, parliament, policy, "
            f"ministers, legislation, political parties, public administration"
        )

        topic_embedding = self.model.encode([expanded_topic], show_progress_bar=False)

        # Use ONLY headline for similarity (content dilutes signal)
        article_texts = [article.headline for article in self.articles]

        # Force embedding recompute for these specific texts
        self._ensure_article_embeddings(texts=article_texts, force=True)

        similarities = cosine_similarity(topic_embedding, self.embeddings)[0]

        relevant = [
            (article, float(sim))
            for article, sim in zip(self.articles, similarities)
            if sim >= threshold
        ]

        relevant.sort(key=lambda x: x[1], reverse=True)

        print(f"Found {len(relevant)} relevant articles (sim >= {threshold})")
        return relevant


    def generate_narrative_summary(self, articles: List[Tuple[NewsArticle, float]], topic: str) -> str:
        """Generate narrative summary (rule-based synthesis). Returns 5-10 sentences."""
        if not articles:
            return f"No significant news coverage found for {topic}."

        top_articles = articles[:10]
        headlines = [a.headline for a, _ in top_articles]
        # Use datetime for proper ordering
        date_objs = [a.datetime for a, _ in top_articles if a.date]
        # human-readable dates (use original string where available)
        dates = [a.date for a, _ in sorted(top_articles, key=lambda x: x[0].datetime) if a.date]

        summary_parts = []
        summary_parts.append(f"Analysis of {len(articles)} articles reveals notable coverage of {topic}.")

        if dates:
            if len(dates) > 1:
                summary_parts.append(f"The reported story spans from {dates[0]} to {dates[-1]}, showing developments over time.")
            else:
                summary_parts.append(f"Coverage concentrates around {dates[0]}.")

        # Key themes / headlines
        summary_parts.append(f"Key coverage included: \"{headlines[0]}\".")
        if len(headlines) > 1:
            # include a second headline as follow-on
            summary_parts.append(f"Follow-up pieces highlighted: \"{headlines[1]}\".")

        # Source diversity
        sources = set(a.source for a, _ in top_articles if a.source)
        if sources:
            summary_parts.append(f"These came from {len(sources)} reputable sources, offering multiple perspectives.")

        avg_relevance = float(np.mean([score for _, score in top_articles]))
        if avg_relevance > 0.6:
            summary_parts.append(f"Overall the selected articles are tightly aligned with the topic (avg relevance {avg_relevance:.2f}).")
        else:
            summary_parts.append("The selected set contains both tightly-focused pieces and tangential reports.")

        # Keep the summary to 5-10 sentences by joining.
        return " ".join(summary_parts)

    def _generate_why_matters(self, article: NewsArticle, score: float) -> str:
        """Generate why-it-matters explanation"""
        reasons = []
        if score > 0.7:
            reasons.append("Highly relevant to the core narrative")
        elif score > 0.5:
            reasons.append("Provides important context")
        else:
            reasons.append("Offers peripheral perspective")

        if article.source:
            reasons.append(f"from reputable source {article.source}")

        # short reason string
        return "; ".join(reasons)

    def build_timeline(self, articles: List[Tuple[NewsArticle, float]]) -> List[Dict]:
        """Build chronological timeline"""
        timeline = []
        for article, score in articles:
            timeline.append({
                'date': article.date,
                'datetime': article.datetime.isoformat() if article.datetime != datetime.min else None,
                'headline': article.headline,
                'url': article.url,
                'source': article.source,
                'relevance_score': score,
                'why_it_matters': self._generate_why_matters(article, score)
            })
        # Sort by datetime (None or datetime.min go to start)
        timeline.sort(key=lambda x: x['datetime'] or '')
        # Remove the auxiliary datetime key for final output if you prefer only 'date'
        for item in timeline:
            item.pop('datetime', None)
        return timeline

    def cluster_articles(self, articles: List[Tuple[NewsArticle, float]]) -> List[Dict]:
        """Cluster articles into narrative themes"""
        if not articles:
            return []

        if len(articles) < 2:
            return [{
                'theme': 'Primary Coverage',
                'article_count': len(articles),
                'articles': [a.to_dict() for a, _ in articles]
            }]

        article_texts = [f"{article.headline}. {article.content[:500]}" for article, _ in articles]
        # Encode cluster-specific embeddings (don't overwrite global embeddings)
        print("Computing embeddings for clustering...")
        cluster_embeddings = self.model.encode(article_texts, show_progress_bar=False)

        clustering = DBSCAN(eps=0.4, min_samples=2, metric='cosine')
        labels = clustering.fit_predict(cluster_embeddings)

        clusters_map = defaultdict(list)
        for idx, label in enumerate(labels):
            clusters_map[int(label)].append(articles[idx])

        cluster_info = []
        for cluster_id, cluster_articles in sorted(clusters_map.items()):
            if cluster_id == -1:
                theme = "Miscellaneous Coverage"
            else:
                theme = self._generate_cluster_theme(cluster_articles)

            avg_relevance = float(np.mean([score for _, score in cluster_articles])) if cluster_articles else 0.0
            cluster_info.append({
                'theme': theme,
                'cluster_id': int(cluster_id),
                'article_count': len(cluster_articles),
                'articles': [a.to_dict() for a, _ in cluster_articles],
                'avg_relevance': avg_relevance
            })
        return cluster_info

    def _generate_cluster_theme(self, articles: List[Tuple[NewsArticle, float]]) -> str:
        """Generate theme name for cluster using most common words in headlines"""
        words = []
        for article, _ in articles:
            for token in article.headline.split():
                token_clean = ''.join(ch for ch in token if ch.isalnum()).lower()
                if len(token_clean) > 4:
                    words.append(token_clean)
        if not words:
            return "General Coverage"
        common = Counter(words).most_common(3)
        theme_words = [word for word, _ in common]
        return " & ".join(theme_words[:2]).title() + " Coverage"

    def build_narrative_graph(self, articles: List[Tuple[NewsArticle, float]]) -> Dict:
        """Build narrative graph showing article relationships (nodes + edges)"""
        nodes = []
        edges = []
        for idx, (article, score) in enumerate(articles):
            nodes.append({
                'id': f"article_{idx}",
                'headline': article.headline,
                'date': article.date,
                'url': article.url,
                'relevance': score
            })

        if len(articles) > 1:
            article_texts = [f"{a.headline}. {a.content[:300]}" for a, _ in articles]
            enc = self.model.encode(article_texts, show_progress_bar=False)
            sims = cosine_similarity(enc)
            for i in range(len(articles)):
                for j in range(i + 1, len(articles)):
                    sim = float(sims[i][j])
                    if sim > 0.5:
                        article_i, _ = articles[i]
                        article_j, _ = articles[j]
                        relation_type = self._determine_relation(article_i, article_j, sim)
                        edges.append({
                            'source': f"article_{i}",
                            'target': f"article_{j}",
                            'relation': relation_type,
                            'similarity': sim
                        })
        return {'nodes': nodes, 'edges': edges}

    def _determine_relation(self, article1: NewsArticle, article2: NewsArticle, similarity: float) -> str:
        """Determine relationship type between articles using temporal order and similarity"""
        if article1.datetime < article2.datetime:
            if similarity > 0.7:
                return "builds_on"
            elif "contrary" in (article2.headline or "").lower() or "however" in (article2.content or "")[:200].lower():
                return "contradicts"
            else:
                return "adds_context"
        else:
            if similarity > 0.8:
                return "reinforces"
            elif similarity > 0.6:
                return "parallel_coverage"
            else:
                return "related"

    def build_narrative(self, topic: str, threshold: float = 0.3) -> Dict:
        """Build complete narrative for topic"""
        relevant_articles = self.filter_relevant_articles(topic, threshold=threshold)

        if not relevant_articles:
            return {
                "topic": topic,
                "narrative_summary": f"No articles found for topic: {topic}",
                "timeline": [],
                "clusters": [],
                "graph": {"nodes": [], "edges": []}
            }

        print("Generating narrative summary...")
        summary = self.generate_narrative_summary(relevant_articles, topic)

        print("Building timeline...")
        timeline = self.build_timeline(relevant_articles)

        print("Clustering articles...")
        clusters = self.cluster_articles(relevant_articles)

        print("Building narrative graph...")
        graph = self.build_narrative_graph(relevant_articles)

        return {
            "topic": topic,
            "article_count": len(relevant_articles),
            "narrative_summary": summary,
            "timeline": timeline,
            "clusters": clusters,
            "graph": graph
        }


def main():
    parser = argparse.ArgumentParser(description='Build narrative from news dataset')
    parser.add_argument('--topic', type=str, required=True, help='Topic to build narrative for')
    parser.add_argument('--dataset', type=str, default='news_dataset.json', help='Path to news dataset')
    parser.add_argument('--min_rating', type=float, default=8.0, help='Minimum source rating')
    parser.add_argument('--threshold', type=float, default=0.1, help='Relevance threshold (0-1)')
    args = parser.parse_args()

    if not Path(args.dataset).exists():
        print(f"Error: Dataset file not found: {args.dataset}", file=sys.stderr)
        print("Please provide the path to the 84MB JSON news dataset", file=sys.stderr)
        sys.exit(1)

    builder = NarrativeBuilder()
    builder.load_dataset(args.dataset, args.min_rating)
    narrative = builder.build_narrative(args.topic, threshold=args.threshold)
    print(json.dumps(narrative, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
