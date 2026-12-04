namespace AiAgentFromScratch;

public record AgentOptions
{
    public required string Model { get; init; }
    public required string ApiKey { get; init; }
    public required string SystemPrompt { get; init; }
    public float Temperature { get; init; } = 0.3f;
    public int MaxOutputTokens { get; init; } = 800;
}
