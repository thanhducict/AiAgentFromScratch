using Google.GenAI;
using Google.GenAI.Types;

using System.Text.Json;

// ============================================================
// AgentTool
// ============================================================

public class AgentTool
{
    public required FunctionDeclaration Definition { get; init; }

    public required Func<string, Task<string>> ExecuteAsync { get; init; }

    public string Name => Definition.Name!;
}


// ============================================================
// ToolRegistry
// ============================================================

public class ToolRegistry
{
    private readonly Dictionary<string, AgentTool> _tools = new(StringComparer.OrdinalIgnoreCase);

    public void Register(AgentTool tool)
    {
        _tools[tool.Name] = tool;
    }

    public IEnumerable<FunctionDeclaration> Definitions =>
        _tools.Values.Select(t => t.Definition);

    public async Task<string> DispatchAsync(FunctionCall call)
    {
        if (call.Name is null ||
            !_tools.TryGetValue(call.Name, out var tool))
        {
            return $"Unknown tool: {call.Name}";
        }

        try
        {
            // Google FunctionCall.Args is already parsed.
            // Convert it to JSON string so our ExecuteAsync
            // can receive the same kind of input as the
            // original OpenAI implementation.
            string arguments = JsonSerializer.Serialize(call.Args);

            return await tool.ExecuteAsync(arguments);
        }
        catch (Exception ex)
        {
            return $"Tool '{call.Name}' failed: {ex.Message}";
        }
    }
}


// ============================================================
// AgentOptions
// ============================================================

public class AgentOptions
{
    public required string Model { get; init; }

    public required string ApiKey { get; init; }

    public required string SystemPrompt { get; init; }
}


// ============================================================
// Main
// ============================================================

public class Program
{
    public static async Task Main()
    {
        // ----------------------------------------------------
        // Configuration
        // ----------------------------------------------------

        var options = new AgentOptions
        {
            Model = "gemini-3.5-flash-lite",

            ApiKey = System.Environment.GetEnvironmentVariable("Gemini__ApiKey")
                ?? throw new InvalidOperationException(
                    "Gemini__ApiKey is not configured."),

            SystemPrompt = "You are a helpful weather assistant."
        };


        // ----------------------------------------------------
        // Google GenAI client
        // ----------------------------------------------------

        var client = new Client(apiKey: options.ApiKey);


        // ----------------------------------------------------
        // Tool registry
        // ----------------------------------------------------

        var registry = new ToolRegistry();

        registry.Register(new AgentTool
        {
            Definition = new FunctionDeclaration
            {
                Name = "get_weather",

                Description =
                    "Get the current weather for a city. " +
                    "Use this when the user asks about weather, " +
                    "temperature, or whether to bring an umbrella.",

                Parameters = new Schema
                {
                    Type = "OBJECT",

                    Properties = new Dictionary<string, Schema>
                    {
                        ["city"] = new Schema
                        {
                            Type = "STRING",
                            Description =
                                "The city name, e.g. 'Paris' or 'Tokyo'."
                        }
                    },

                    Required = ["city"]
                }
            },

            ExecuteAsync = async arguments =>
            {
                var args = JsonSerializer.Deserialize<Dictionary<string, string>>(
                    arguments);

                var city = args?["city"] ?? "";

                // Fake API call for testing.
                await Task.Delay(100);

                return city.ToLowerInvariant() switch
                {
                    "paris" =>
                        "Paris is currently 12°C with light rain.",

                    "tokyo" =>
                        "Tokyo is currently 18°C and cloudy.",

                    "hanoi" =>
                        "Hanoi is currently 25°C and sunny.",

                    _ =>
                        $"The weather in {city} is currently unknown."
                };
            }
        });


        // ----------------------------------------------------
        // Build Google request configuration
        // ----------------------------------------------------

        var config = new GenerateContentConfig
        {
            SystemInstruction = new Content
            {
                Parts =
                [
                    new Part
                    {
                        Text = options.SystemPrompt
                    }
                ]
            },

            Tools =
            [
                new Tool
                {
                    FunctionDeclarations = registry.Definitions.ToList()
                }
            ]
        };


        // ----------------------------------------------------
        // Conversation history
        // ----------------------------------------------------

        var contents = new List<Content>();

        Console.WriteLine("Weather Assistant");
        Console.WriteLine("Type 'exit' to quit.");
        Console.WriteLine();


        // ----------------------------------------------------
        // Chat loop
        // ----------------------------------------------------

        while (true)
        {
            Console.Write("You: ");

            var userInput = Console.ReadLine();

            if (string.IsNullOrWhiteSpace(userInput))
                continue;

            if (userInput.Equals("exit", StringComparison.OrdinalIgnoreCase))
            {
                break;
            }

            // Add user message
            contents.Add(new Content
            {
                Role = "user",

                Parts =
                [
                    new Part
                    {
                        Text = userInput
                    }
                ]
            });


            // ------------------------------------------------
            // Agent loop
            // ------------------------------------------------

            while (true)
            {
                var response = await client.Models.GenerateContentAsync(
                    model: options.Model,
                    contents: contents,
                    config: config);

                var modelContent = response.Candidates?.FirstOrDefault()?.Content;

                if (modelContent == null)
                {
                    Console.WriteLine("No response from model.");
                    break;
                }

                // --------------------------------------------
                // Check whether model wants to call a tool
                // --------------------------------------------

                var functionCalls = modelContent.Parts?
                    .Where(p => p.FunctionCall != null)
                    .Select(p => p.FunctionCall!)
                    .ToList();


                if (functionCalls is { Count: > 0 })
                {
                    // IMPORTANT:
                    // Add the model's FunctionCall message
                    // to conversation history first.
                    contents.Add(modelContent);


                    foreach (var call in functionCalls)
                    {
                        Console.WriteLine(
                            $"[Tool call] {call.Name}");

                        var result =
                            await registry.DispatchAsync(call);


                        Console.WriteLine(
                            $"[Tool result] {result}");


                        // ------------------------------------
                        // Send tool result back to Gemini
                        // ------------------------------------

                        contents.Add(new Content
                        {
                            Role = "user",

                            Parts =
                            [
                                new Part
                                {
                                    FunctionResponse =
                                        new FunctionResponse
                                        {
                                            Name = call.Name,

                                            Response =
                                                new Dictionary<string, object>
                                                {
                                                    ["result"] = result
                                                }
                                        }
                                }
                            ]
                        });
                    }

                    // Gemini must see the tool result before
                    // it can produce the final answer.
                    continue;
                }


                // --------------------------------------------
                // Normal text response
                // --------------------------------------------

                Console.WriteLine();
                Console.WriteLine($"Assistant: {response.Text}");
                Console.WriteLine();

                // The model's final answer should also become
                // part of the conversation history.
                contents.Add(modelContent);

                break;
            }
        }
    }
}