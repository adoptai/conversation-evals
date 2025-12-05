#!/usr/bin/env python3
"""Generate structured conversations from PRD descriptions using LLM."""

import os
import pandas as pd
import json
import argparse
import time
from typing import List, Dict, Any, Optional
from openai import OpenAI
try:
    from dotenv import load_dotenv
    load_dotenv()  # Load .env file if it exists
except ImportError:
    pass

def load_prd_csv(csv_file_path: str) -> pd.DataFrame:
    """
    Load PRD conversation data from a CSV file with columns: id, query, description
    
    Args:
        csv_file_path: Path to the CSV file
    
    Returns:
        pandas DataFrame with validated columns
    """
    if not os.path.exists(csv_file_path):
        raise FileNotFoundError(f"CSV file not found: {csv_file_path}")
    
    # Read CSV file
    df = pd.read_csv(csv_file_path)
    
    # Validate required columns
    required_columns = ["id", "query", "description"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV file missing required columns: {missing_columns}")
    
    return df


def convert_description_to_conversation(
    query: str,
    description: str,
    client: OpenAI,
    model: str = "gpt-4",
    temperature: float = 0.7,
    max_tokens: int = 2000,
    max_retries: int = 3
) -> List[Dict[str, Any]]:
    """
    Use LLM to convert natural language description into structured conversation turns.
    
    Args:
        query: The initial user query (will be used as first turn's user message)
        description: Natural language description of the conversation flow
        client: OpenAI client instance
        model: LLM model to use
        temperature: Temperature setting for LLM
        max_tokens: Maximum tokens for response
        max_retries: Maximum number of retry attempts
    
    Returns:
        List of dictionaries with turn_number, user_message, expected_response
    """
    prompt = f"""You are a conversation designer. Given a user's initial query and a description of how a conversation should flow, generate a structured multi-turn conversation.

Initial User Query: "{query}"

Conversation Description: "{description}"

Your task is to:
1. Use the initial query as the first user message (turn 1)
2. Generate realistic user messages and expected agent responses for each turn based on the description
3. Ensure turns are sequential, contextually connected, and maintain conversation history
4. Return a JSON array with the following structure:

[
  {{
    "turn_number": 1,
    "user_message": "the initial query or a natural variation",
    "expected_response": "the agent's expected response"
  }},
  {{
    "turn_number": 2,
    "user_message": "the next user message",
    "expected_response": "the agent's expected response"
  }}
]

Important:
- Turn numbers must start at 1 and increment sequentially
- The first user_message should be based on or match the initial query
- Each turn should build on previous context
- Expected responses should be realistic and helpful
- Return ONLY valid JSON, no additional text or markdown formatting
"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that generates structured conversation data in JSON format."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Extract JSON from response
            content = response.choices[0].message.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith("```json"):
                content = content[7:] 
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            # Parse JSON
            turns = json.loads(content)
            
            # Validate structure
            if not isinstance(turns, list):
                raise ValueError("LLM response is not a list")
            
            # Validate each turn
            for i, turn in enumerate(turns):
                if not isinstance(turn, dict):
                    raise ValueError(f"Turn {i+1} is not a dictionary")
                required_fields = ["turn_number", "user_message", "expected_response"]
                missing_fields = [field for field in required_fields if field not in turn]
                if missing_fields:
                    raise ValueError(f"Turn {i+1} missing required fields: {missing_fields}")
                if not isinstance(turn["turn_number"], int):
                    raise ValueError(f"Turn {i+1} turn_number must be an integer")
                if turn["turn_number"] != i + 1:
                    raise ValueError(f"Turn {i+1} has incorrect turn_number: {turn['turn_number']}, expected {i+1}")
            
            # Ensure first turn uses the query
            if len(turns) > 0:
                turns[0]["user_message"] = query
            
            return turns
            
        except json.JSONDecodeError as e:
            if attempt < max_retries - 1:
                print(f"JSON parsing error (attempt {attempt + 1}/{max_retries}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                raise ValueError(f"Failed to parse LLM response as JSON after {max_retries} attempts: {e}")
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Error (attempt {attempt + 1}/{max_retries}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                raise


def expand_conversations(
    df: pd.DataFrame,
    client: OpenAI,
    model: str = "gpt-4",
    temperature: float = 0.7,
    max_tokens: int = 2000,
    conversation_id_prefix: str = "conv"
) -> pd.DataFrame:
    """
    Expand each input row into multiple output rows (one per conversation turn).
    
    Args:
        df: Input DataFrame with id, query, description columns
        client: OpenAI client instance
        model: LLM model to use
        temperature: Temperature setting for LLM
        max_tokens: Maximum tokens for response
        conversation_id_prefix: Prefix for Conversation_ID generation
    
    Returns:
        DataFrame with columns: Conversation_ID, Turn_Number, User_Message, Expected_Response
    """
    output_rows = []
    success_count = 0
    failure_count = 0
    failed_ids = []
    
    for idx, row in df.iterrows():
        # Check for NaN values before processing
        if pd.isna(row["id"]):
            print(f"  ✗ Skipping row {idx + 1}: id is NaN")
            failure_count += 1
            failed_ids.append("NaN")
            continue
        
        row_id = str(row["id"])
        query = str(row["query"]) if not pd.isna(row["query"]) else ""
        description = str(row["description"]) if not pd.isna(row["description"]) else ""
        
        query = query.strip()
        description = description.strip()
        
        # Validate non-empty after stripping
        if not query:
            print(f"  ✗ Skipping row {idx + 1} (id: {row_id}): query is empty or NaN")
            failure_count += 1
            failed_ids.append(row_id)
            continue
        
        if not description:
            print(f"  ✗ Skipping row {idx + 1} (id: {row_id}): description is empty or NaN")
            failure_count += 1
            failed_ids.append(row_id)
            continue
        
        print(f"Processing row {idx + 1}/{len(df)} (id: {row_id})...")
        
        try:
            # Convert description to conversation turns
            turns = convert_description_to_conversation(
                query=query,
                description=description,
                client=client,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Validate that we got turns
            if not turns or len(turns) == 0:
                print(f"  ✗ Error processing row {idx + 1} (id: {row_id}): LLM returned empty turns")
                failure_count += 1
                failed_ids.append(row_id)
                continue
            
            # Generate Conversation_ID
            conversation_id = f"{conversation_id_prefix}_{row_id}"
            
            # Expand into output rows
            for turn in turns:
                output_rows.append({
                    "Conversation_ID": conversation_id,
                    "Turn_Number": turn["turn_number"],
                    "User_Message": turn["user_message"],
                    "Expected_Response": turn["expected_response"]
                })
            
            print(f"  ✓ Generated {len(turns)} turns for conversation {conversation_id}")
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ Error processing row {idx + 1} (id: {row_id}): {type(e).__name__}: {e}")
            failure_count += 1
            failed_ids.append(row_id)
            continue
    
    # Print summary
    print(f"\n{'='*50}")
    print("PROCESSING SUMMARY")
    print(f"{'='*50}")
    print(f"Total rows processed: {len(df)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failure_count}")
    if failed_ids:
        print(f"Failed IDs: {', '.join(failed_ids)}")
    print()
    
    # Create output DataFrame
    output_df = pd.DataFrame(output_rows)
    
    # Sort by Conversation_ID and Turn_Number
    if len(output_df) > 0:
        output_df = output_df.sort_values(["Conversation_ID", "Turn_Number"]).reset_index(drop=True)
    
    return output_df


def save_conversations_csv(df: pd.DataFrame, output_path: str):
    """
    Save expanded conversations to CSV file matching conversation_evals.py format.
    
    Args:
        df: DataFrame with Conversation_ID, Turn_Number, User_Message, Expected_Response columns
        output_path: Path to output CSV file
    """
    # Validate output DataFrame has required columns
    required_columns = ["Conversation_ID", "Turn_Number", "User_Message", "Expected_Response"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Output DataFrame missing required columns: {missing_columns}")
    
    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Save to CSV (pandas will automatically quote fields containing commas)
    df.to_csv(output_path, index=False)
    
    print(f"\n{'='*50}")
    print("CONVERSATIONS SAVED TO CSV")
    print(f"{'='*50}")
    print(f"Output file: {output_path}")
    print(f"Total conversations: {df['Conversation_ID'].nunique() if len(df) > 0 else 0}")
    print(f"Total turns: {len(df)}")


def main():
    """Main function to generate conversations from PRD descriptions."""
    parser = argparse.ArgumentParser(
        description="Generate structured conversations from PRD descriptions using LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python PRD_evals/generate_conversations.py --input-csv prd_input.csv --output-csv prd_output.csv
  
  # With custom LLM settings
  python PRD_evals/generate_conversations.py --input-csv prd_input.csv --output-csv prd_output.csv --llm-model gpt-4 --temperature 0.7
  
  # With API key from command line
  python PRD_evals/generate_conversations.py --input-csv prd_input.csv --llm-api-key YOUR_KEY
        """
    )
    
    parser.add_argument(
        '--input-csv',
        type=str,
        required=True,
        help='Path to input CSV file with id, query, description columns'
    )
    
    parser.add_argument(
        '--output-csv',
        type=str,
        default='PRD_evals/generated_conversations.csv',
        help='Path to output CSV file (default: PRD_evals/generated_conversations.csv)'
    )
    
    parser.add_argument(
        '--llm-api-key',
        type=str,
        default=None,
        help='OpenAI API key (or use OPENAI_API_KEY environment variable)'
    )
    
    parser.add_argument(
        '--llm-model',
        type=str,
        default='gpt-4',
        help='LLM model to use (default: gpt-4)'
    )
    
    parser.add_argument(
        '--conversation-id-prefix',
        type=str,
        default='conv',
        help='Prefix for Conversation_ID generation (default: conv)'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='LLM temperature setting (default: 0.7)'
    )
    
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=2000,
        help='Maximum tokens for LLM response (default: 2000)'
    )
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.llm_api_key or os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key required. Provide via --llm-api-key or OPENAI_API_KEY environment variable.")
    
    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)
    
    print("Starting conversation generation process...")
    print(f"Input CSV: {args.input_csv}")
    print(f"Output CSV: {args.output_csv}")
    print(f"LLM Model: {args.llm_model}")
    print(f"Temperature: {args.temperature}")
    print(f"Conversation ID Prefix: {args.conversation_id_prefix}")
    print()
    
    try:
        # Load input CSV
        print("Loading input CSV...")
        input_df = load_prd_csv(args.input_csv)
        print(f"Loaded {len(input_df)} rows from input CSV")
        print()
        
        # Expand conversations
        print("Generating conversations...")
        output_df = expand_conversations(
            df=input_df,
            client=client,
            model=args.llm_model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            conversation_id_prefix=args.conversation_id_prefix
        )
        print()
        
        # Save output CSV
        if len(output_df) > 0:
            save_conversations_csv(output_df, args.output_csv)
        else:
            print("Warning: No conversations were generated. Check your input data and LLM responses.")
        
        print("\nConversation generation process completed.")
        
    except Exception as e:
        print(f"Failed to generate conversations: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

