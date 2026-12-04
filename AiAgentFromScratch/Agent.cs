using Google.GenAI;
using Google.GenAI.Types;
using System.Text;

namespace AiAgentFromScratch;

public class Agent(AgentOptions options)
{
    private readonly Client _client = new(apiKey: options.ApiKey);
    private readonly AgentOptions _options = options;
    private readonly List<Content> _history = [];

    public async Task<string> SendAsync(string userMessage)
    {
        // 1. Observe: record the user's input.
        _history.Add(new Content
        {
            Role = "user",
            Parts =
            [
                new Part { Text = userMessage }
            ]
        });

        // 2. Think: ask the model, given the whole conversation.
        var config = new GenerateContentConfig
        {
            SystemInstruction = new Content
            {
                Parts =
                [
                    new Part { Text = _options.SystemPrompt }
                ]
            },

            Temperature = _options.Temperature,
            MaxOutputTokens = _options.MaxOutputTokens
        };

        GenerateContentResponse response =
            await _client.Models.GenerateContentAsync(
                model: _options.Model,
                contents: _history,
                config: config);

        string answer = response.Text ?? string.Empty;

        // 3. Remember: record the assistant's reply for future turns.
        _history.Add(new Content
        {
            Role = "model",
            Parts =
            [
                new Part { Text = answer }
            ]
        });

        return answer;
    }

    public async Task<string> SendStreamingAsync(string userMessage, Action<string> onFragment)
    {
        // 1. Observe: record the user's input.
        _history.Add(new Content
        {
            Role = "user",
            Parts =
            [
                new Part { Text = userMessage }
            ]
        });

        // 2. Think: ask the model, given the whole conversation.
        var config = new GenerateContentConfig
        {
            SystemInstruction = new Content
            {
                Parts =
                [
                    new Part { Text = _options.SystemPrompt }
                ]
            },

            Temperature = _options.Temperature,
            MaxOutputTokens = _options.MaxOutputTokens
        };

        var result = new StringBuilder();
        Console.Write($"\nStudy Buddy: ");
        await foreach (var chunk in _client.Models.GenerateContentStreamAsync(
            model: _options.Model,
            contents: _history,
            config: config))
        {
            foreach (var part in chunk.Candidates?.FirstOrDefault()?.Content?.Parts ?? [])
            {
                if (part.Text is not null)
                {
                    onFragment(part.Text);
                    result.Append(part.Text);
                }
            }
        }
        Console.WriteLine();

        string answer = result.ToString();

        // 3. Remember: record the assistant's reply for future turns.
        _history.Add(new Content
        {
            Role = "model",
            Parts =
            [
                new Part { Text = answer }
            ]
        });

        return answer;
    }

    // Start a fresh session.
    public void Reset()
    {
        _history.Clear();
    }

    public int MessageCount => _history.Count;
}
