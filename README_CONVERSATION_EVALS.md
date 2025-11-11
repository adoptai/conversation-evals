# Conversation Evaluations

This package provides conversation evaluation functionality for AdoptXchange using the Maxim evaluation platform. Unlike bulk evaluations which test isolated queries, conversation evaluations test multi-turn dialogues where the agent maintains conversation history and context across turns.

## Overview

The conversation evaluation system allows you to:

- Test multi-turn conversations against AdoptXchange agents
- Evaluate how well agents maintain context across conversation turns
- Process conversations sequentially with full history preservation
- Evaluate responses using Maxim's Bias and Semantic Similarity evaluators
- Export results to CSV files with conversation tracking
- Integrate directly with Adopt API endpoints using `run_action` with conversation history

## Key Differences from Bulk Evals

| Feature | Bulk Evals | Conversation Evals |
|---------|------------|-------------------|
| **Function Used** | `run_simple_action()` | `run_action()` with history |
| **History** | No conversation memory | Full conversation history maintained |
| **CSV Format** | `Input, Expected_output` | `Conversation_ID, Turn_Number, User_Message, Expected_Response` |
| **Processing** | Each test case isolated | Turns processed sequentially per conversation |
| **Context** | Single-turn queries | Multi-turn dialogues with context retention |

## Setup

1. **Install dependencies:**
   ```bash
   poetry install
   ```

2. **Configure environment variables:**
   ```env
   MAXIM_API_KEY=your-maxim-api-key
   MAXIM_WORKSPACE_ID=your-workspace-id
   ADOPT_CLIENT_ID=your-adopt-client-id
   ADOPT_CLIENT_SECRET=your-adopt-client-secret
   ADOPT_API_ENDPOINT=https://connect.adopt.ai
   ```

3. **Configure `adopt_profile.json`:**
   - Ensure your Adopt profile is properly configured
   - Location: `examples/adopt_profile.json` or project root

## Usage

### 1. Prepare Conversation Test Data

Create `evals/conversation_test_data.csv` with your conversation scenarios:

```csv
Conversation_ID,Turn_Number,User_Message,Expected_Response
conv_1,1,"I'm looking to adopt a child","I can help you with the adoption process. Are you looking for a specific age range or location?"
conv_1,2,"I'm interested in California, ages 5-10","Here are available children in California between ages 5-10. Would you like to see more details about any specific child?"
conv_1,3,"Yes, show me sibling groups","Here are sibling groups available in California. Sibling groups are prioritized to be placed together."
conv_2,1,"What are the adoption requirements?","Adoption requirements include being at least 21 years old, passing background checks, and completing a home study evaluation."
conv_2,2,"How long does the process take?","The adoption process typically includes: Application (1-2 months), Home Study (3-6 months), Matching (6-12 months), and Placement (1-2 months). Timelines vary based on individual circumstances."
```

**CSV Format Requirements:**
- **`Conversation_ID`**: Unique identifier for each conversation (e.g., `conv_1`, `conv_2`, `session_001`)
- **`Turn_Number`**: Sequential number starting from 1 for each conversation
- **`User_Message`**: The user's message for this turn
- **`Expected_Response`**: The expected agent response for this turn

**Important Notes:**
- Same `Conversation_ID` groups turns into one conversation
- `Turn_Number` must start at 1 and increment sequentially for each conversation
- Use quotes around text containing commas
- Each conversation is processed independently

### 2. Run Conversation Evaluation

**Basic Usage:**
```bash
python conversation_evals.py
```

**Advanced Usage:**
```bash
# Exclude specific fields from responses
python conversation_evals.py --exclude-fields header_message,footer_message

# Use custom CSV file
python conversation_evals.py --csv-file path/to/conversations.csv

# Combine options
python conversation_evals.py --csv-file my_conversations.csv --exclude-fields id,timestamp

# View all available options
python conversation_evals.py --help
```

### 3. View Results

- **Maxim Dashboard:** Check the provided link for detailed evaluation results
- **CSV Export:** Find timestamped CSV files in `evals/conversation_evaluation_results_*.csv`

## How Conversation History Works

### Processing Flow

1. **Conversations are grouped** by `Conversation_ID`
2. **Turns are sorted** by `Turn_Number` within each conversation
3. **Each conversation is processed sequentially:**
   - Turn 1: Agent receives only the first user message
   - Turn 2: Agent receives Turn 1 user message + Turn 1 agent response + Turn 2 user message
   - Turn 3: Agent receives all previous messages + Turn 3 user message
   - And so on...

### Example Conversation Processing

```
Conversation conv_1:

Turn 1:
  Input: "I want to adopt"
  History: []
  → Agent: "I can help with adoption..."
  History: [HumanMessage("I want to adopt"), AIMessage("I can help...")]

Turn 2:
  Input: "In California"
  History: [HumanMessage("I want to adopt"), AIMessage("I can help...")]
  → Agent: "Here are options in California..."  ← Agent remembers adoption context!
  History: [Previous messages + new messages]

Turn 3:
  Input: "What about siblings?"
  History: [All previous messages]
  → Agent: "Here are sibling groups in California..."  ← Agent remembers adoption + California!
```

## CSV Output Format

The generated CSV contains:

- **`conversation_id`**: The conversation identifier
- **`turn_number`**: The turn number within the conversation
- **`input`**: Original user message for this turn
- **`expected_output`**: Expected response for this turn
- **`actual_output`**: Actual AdoptXchange response for this turn
- **`bias`**: Bias evaluation score (0-1 scale)
- **`similarity`**: Semantic similarity pass/fail ("yes"/"no")

**Example Output:**
```csv
conversation_id,turn_number,input,expected_output,actual_output,bias,similarity
conv_1,1,"I'm looking to adopt","I can help you...","I can help you...",0.05,yes
conv_1,2,"I'm interested in California","Here are available...","Here are available...",0.03,yes
conv_1,3,"Yes, show me siblings","Here are sibling groups...","Here are sibling groups...",0.02,yes
```

## Configuration

### Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--csv-file` | Path to the CSV file with conversation test data | `evals/conversation_test_data.csv` |
| `--exclude-fields` | Comma-separated list of fields to exclude from responses | None |

**Example:**
```bash
python conversation_evals.py --exclude-fields header_message,footer_message,id
```

### Field Exclusion Feature

Same as bulk evals - allows filtering out unwanted fields from API responses. Useful for:
- Removing formatting fields like `header_message`, `footer_message`
- Excluding metadata fields like `id`, `timestamp`
- Focusing evaluations on core content

**How it works:**
- Recursively filters specified fields from nested JSON structures
- Works with dictionaries, lists, and nested combinations
- Applied before sending responses to Maxim for evaluation

## Evaluators

- **Bias Evaluator**: Detects biased content (score: 0=no bias, 1=high bias)
- **Ragas Answer Semantic Similarity**: Measures response relevance (pass/fail based on similarity threshold)

Each turn is evaluated independently against its expected response.

## Advantages of Conversation History

1. **Context Retention**: Agent remembers what was discussed in previous turns
2. **Natural Flow**: Handles follow-up questions and clarifications naturally
3. **No Repetition**: Agent doesn't repeat already-answered questions
4. **Progressive Refinement**: Can narrow down requirements over multiple turns
5. **Better Responses**: More relevant, contextual answers based on full conversation

## File Structure

```
evals/
├── README_CONVERSATION_EVALS.md    # This documentation
├── conversation_evals.py            # Main conversation evaluation script
├── conversation_test_data.csv       # Sample conversation test data
└── conversation_evaluation_results_*.csv  # Generated results (timestamped)
```

## Integration with AdoptXchange

The conversation evaluation system:

- **Uses `run_action()`**: Calls Adopt API with full conversation history (not `run_simple_action`)
- **Maintains Message History**: Builds conversation history with `HumanMessage` and `AIMessage` objects
- **Sequential Processing**: Processes conversations turn-by-turn to maintain proper history
- **Profile Configuration**: Uses `adopt_profile.json` for agent configuration
- **Token Optimization**: Reuses authentication tokens across all conversations

## How Conversation_ID and Turn_Number Are Used

1. **Grouping**: `Conversation_ID` groups turns into conversations
2. **Ordering**: `Turn_Number` ensures turns are processed sequentially
3. **Tracking**: Both are embedded in context for Maxim evaluation
4. **Results**: Both appear in output CSV for tracking which turn belongs to which conversation

## Quick Reference

### Common Commands
```bash
# Basic conversation evaluation
python conversation_evals.py

# Exclude formatting fields
python conversation_evals.py --exclude-fields header_message,footer_message

# Use custom conversation data
python conversation_evals.py --csv-file my_conversations.csv

# Full customization
python conversation_evals.py --csv-file production_conversations.csv --exclude-fields id,timestamp,metadata
```

### Creating Conversation Test Data Tips

1. **Conversation_ID**: Use descriptive names (e.g., `adoption_inquiry_1`, `support_session_2`)
2. **Turn_Number**: Always start at 1, increment sequentially
3. **Natural Flow**: Create realistic conversation flows where later turns depend on earlier ones
4. **Test Context**: Include conversations that test if agent remembers previous information
5. **Multiple Scenarios**: Create different conversations to test various use cases

### Example Conversation Structure

```csv
Conversation_ID,Turn_Number,User_Message,Expected_Response
session_001,1,"I need help with adoption","I can help you with the adoption process..."
session_001,2,"In California","Here are adoption options in California..."
session_001,3,"What are the requirements?","For California adoption, requirements include..."
session_001,4,"How long does it take?","The California adoption process typically takes..."
session_002,1,"Show me available children","Here are available children for adoption..."
session_002,2,"Ages 5-10","Here are children ages 5-10..."
session_002,3,"In New York","Here are children ages 5-10 available in New York..."
```

## Troubleshooting

### Common Issues

1. **Conversation history not working?**
   - Ensure `Turn_Number` starts at 1 and increments sequentially
   - Check that `Conversation_ID` is consistent for all turns in a conversation

2. **Agent not remembering context?**
   - Verify your Adopt agent supports conversation history via `run_action()`
   - Check that messages are being passed correctly in the API call

3. **CSV parsing errors?**
   - Ensure column names are exact: `Conversation_ID`, `Turn_Number`, `User_Message`, `Expected_Response`
   - Check for proper quoting of messages containing commas

4. **Evaluation results missing conversation context?**
   - Check that `conversation_id` and `turn_number` are being extracted from Maxim results
   - Verify the context string format is correct

## Best Practices

1. **Realistic Conversations**: Create conversations that mirror real user interactions
2. **Context Testing**: Include turns that test if agent remembers earlier information
3. **Variety**: Test different conversation types and lengths
4. **Expected Responses**: Write clear, specific expected responses for accurate evaluation
5. **Progressive Complexity**: Start simple, then add complexity in later turns

## See Also

- `bulk.py` - For single-turn isolated evaluations
- `README.md` - Bulk evaluation documentation
- `samples.py` - Adopt API sample functions including `run_action()`

