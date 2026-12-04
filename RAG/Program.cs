
using Google.GenAI;

// ============================================================
// CONFIGURATION
// ============================================================

string apiKey = Environment.GetEnvironmentVariable("Gemini__ApiKey")
    ?? throw new InvalidOperationException(
        "Gemini__ApiKey environment variable is not configured.");

const string EmbeddingModel = "gemini-embedding-001";
const string ChatModel = "gemini-3.5-flash-lite";

var client = new Client(apiKey: apiKey);

// ============================================================
// CHUNKING
// ============================================================

static IEnumerable<string> Chunk(
    string text,
    int maxChars = 1500,
    int overlap = 200)
{
    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChars);

    if (overlap < 0 || overlap >= maxChars)
        throw new ArgumentOutOfRangeException(nameof(overlap));

    for (int start = 0; start < text.Length; start += maxChars - overlap)
    {
        int length = Math.Min(maxChars, text.Length - start);

        yield return text.Substring(start, length);

        if (start + length >= text.Length)
            break;
    }
}

// ============================================================
// EMBEDDING HELPER
// ============================================================

async Task<float[]> GenerateEmbeddingAsync(string text)
{
    var response = await client.Models.EmbedContentAsync(model: EmbeddingModel, contents: text);

    return response.Embeddings![0].Values!.Select(x => (float)x).ToArray();
}

// ============================================================
// INGEST
// Document -> Chunks -> Embeddings -> Vector Store
// ============================================================

async Task IngestAsync(InMemoryVectorStore store, string text)
{
    Console.WriteLine("========== INGESTING DOCUMENT ==========");

    int chunkIndex = 0;

    foreach (string chunk in Chunk(text, maxChars: 1500, overlap: 200))
    {
        float[] embedding = await GenerateEmbeddingAsync(chunk);

        store.Add(chunkIndex, chunk, embedding);

        Console.WriteLine(
            $"Stored Chunk {chunkIndex} | " +
            $"Characters: {chunk.Length} | " +
            $"Dimensions: {embedding.Length}");

        chunkIndex++;
    }

    Console.WriteLine();
    Console.WriteLine($"Total chunks stored: {chunkIndex}");
    Console.WriteLine("========================================");
}

// ============================================================
// ASK
// Question -> Embedding -> Retrieval -> Context -> Gemini
// ============================================================

async Task<string> AskAsync(InMemoryVectorStore store, string question)
{
    // 1. Embed the question.
    float[] queryEmbedding = await GenerateEmbeddingAsync(question);

    // 2. Retrieve the most relevant chunks.
    var results = store.Search(queryEmbedding, topK: 4).ToList();

    // 3. Print retrieval results.
    Console.WriteLine();
    Console.WriteLine("========== RAG RETRIEVAL ==========");
    Console.WriteLine($"Question: {question}");
    Console.WriteLine($"Retrieved chunks: {results.Count}");
    Console.WriteLine();

    foreach (var result in results)
    {
        Console.WriteLine(
            $"Chunk {result.ChunkIndex} | " +
            $"Similarity: {result.Score:F4}");

        Console.WriteLine(result.Text);
        Console.WriteLine(new string('-', 80));
    }

    // 4. Build context.
    string context = string.Join("\n---\n",results.Select(r => $"[Chunk {r.ChunkIndex}]\n{r.Text}"));

    // 5. Build grounded prompt.
    string prompt =
        "Answer the question using ONLY the context below. " +
        "If the answer is not in the context, say you don't know. " +
        "Do not use outside knowledge.\n\n" +
        "CONTEXT:\n" + context +
        "\n\nQUESTION:\n" + question;

    // 6. Generate answer using Gemini.
    var response = await client.Models.GenerateContentAsync( model: ChatModel, contents: prompt);

    string answer = response.Text ?? "I don't know.";

    Console.WriteLine();
    Console.WriteLine("========== RAG ANSWER ==========");
    Console.WriteLine(answer);
    Console.WriteLine("================================");

    return answer;
}

// ============================================================
// MAIN
// ============================================================

var store = new InMemoryVectorStore();

// Step 1: Ingest document.
var document = File.ReadAllText("TDK.txt");
await IngestAsync(store, document);

// Step 2: Ask questions.
while (true)
{
    Console.WriteLine();
    Console.Write("Ask a question (or type 'exit'): ");

    string? question = Console.ReadLine();

    if (string.IsNullOrWhiteSpace(question))
        continue;

    if (question.Equals("exit", StringComparison.OrdinalIgnoreCase))
        break;

    await AskAsync(store, question);
}

// ============================================================
// DOCUMENT
// ============================================================

public record Document(int ChunkIndex, string Text, ReadOnlyMemory<float> Embedding);

// ============================================================
// IN-MEMORY VECTOR STORE
// ============================================================

public class InMemoryVectorStore
{
    private readonly List<Document> _docs = new();

    public void Add(int chunkIndex, string text, ReadOnlyMemory<float> embedding)
    {
        _docs.Add(new Document(chunkIndex, text, embedding));
    }

    public IEnumerable<(int ChunkIndex, string Text, float Score)> Search(ReadOnlyMemory<float> query, int topK)
    {
        return _docs.Select(d => (d.ChunkIndex, d.Text, Score: Cosine(d.Embedding.Span, query.Span)))
            .OrderByDescending(x => x.Score)
            .Take(topK);
    }

    private static float Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Embedding dimensions do not match.");

        float dot = 0;
        float na = 0;
        float nb = 0;

        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }

        return dot / (MathF.Sqrt(na) * MathF.Sqrt(nb) + 1e-9f);
    }
}
