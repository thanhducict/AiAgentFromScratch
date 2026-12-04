using AiAgentFromScratch;
using Google.GenAI.Types;

var options = new AgentOptions
{
    Model = "gemini-3.5-flash-lite",
    ApiKey = System.Environment.GetEnvironmentVariable("Gemini__ApiKey")
        ?? throw new InvalidOperationException("Gemini__ApiKey is not configured."),
    SystemPrompt =
        "You are Study Buddy, a patient tutor. Explain ideas simply, " +
        "use short examples, and end each answer with one question that " +
        "checks the learner's understanding. If asked about something " +
        "unrelated to learning, gently steer back to studying."
};

var agent = new Agent(options);
Console.WriteLine("Study Buddy is ready! Type /reset to start over, /exit to quit.\n");

List<Content> history = [];

var config = new GenerateContentConfig
{
    SystemInstruction = new Content
    {
        Parts =
        [
            new Part
            {
                Text = "You are a friendly C# tutor."
            }
        ]
    },
    Temperature = 0.2,
    MaxOutputTokens = 500
};

while (true)
{
    Console.Write("\nYou: ");
    string? input = Console.ReadLine();
    if (string.IsNullOrWhiteSpace(input))
    {
        continue;
    }

    if (input == "/exit")
    {
        break;
    }

    if (input == "/reset")
    {
        agent.Reset();
        Console.WriteLine("(session reset)\n");
        continue;
    }

    try
    {
        //string reply = await agent.SendAsync(input);
        //Console.WriteLine($"\nStudy Buddy: {reply}\n");
        
        string reply = await agent.SendStreamingAsync(input, fragment => Console.Write(fragment));
    }
    catch (Exception ex)
    {
        Console.WriteLine($"\n[error] {ex.Message}\n");
    }
}
