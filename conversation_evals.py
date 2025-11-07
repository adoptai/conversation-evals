#!/usr/bin/env python3
"""Conversation evaluation functionality using maxim-py for AdoptXchange."""

import os
import pandas as pd
import json
import ast
import requests
import argparse
from typing import List, Any, Dict, Union
from collections import defaultdict
from maxim import maxim
from maxim.models import YieldedOutput
try:
    from dotenv import load_dotenv
    load_dotenv()  # Load .env file if it exists
except ImportError:
    pass

try:
    from examples import read_env
except ImportError:
    # Fallback if examples module not available
    class AdoptEnv:
        def __init__(self):
            self.MAXIM_API_KEY = os.environ.get('MAXIM_API_KEY', '')
            self.MAXIM_WORKSPACE_ID = os.environ.get('MAXIM_WORKSPACE_ID', '')
            self.ADOPT_API_ENDPOINT = os.environ.get('ADOPT_API_ENDPOINT', '')
            self.ADOPT_CLIENT_ID = os.environ.get('ADOPT_CLIENT_ID', '')
            self.ADOPT_CLIENT_SECRET = os.environ.get('ADOPT_CLIENT_SECRET', '')
    
    def read_env():
        return AdoptEnv()

from samples import run_action, load_adopt_profile, get_auth_token
from langchain_core.messages import HumanMessage, AIMessage

# Get environment variables
adopt_env = read_env()

# Initialize Maxim SDK
maxim_client = maxim.Maxim({"api_key": adopt_env.MAXIM_API_KEY })

def filter_json_fields(data: Union[Dict, List, Any], exclude_fields: List[str]) -> Union[Dict, List, Any]:
    """
    Custom serializer that filters out specified fields from JSON data.
    
    Args:
        data: The JSON data (dict, list, or primitive) to filter
        exclude_fields: List of field names to exclude from the result
        
    Returns:
        Filtered data with excluded fields removed
    """
    if not exclude_fields:
        return data
    
    if isinstance(data, dict):
        # Create a new dict excluding specified fields
        filtered_dict = {}
        for key, value in data.items():
            if key not in exclude_fields:
                # Recursively filter nested structures
                filtered_dict[key] = filter_json_fields(value, exclude_fields)
        return filtered_dict
    
    elif isinstance(data, list):
        # Recursively filter each item in the list
        return [filter_json_fields(item, exclude_fields) for item in data]
    
    else:
        # Return primitive values as-is
        return data

def load_conversation_data_from_csv(csv_file_path: str) -> Dict[str, List[Dict]]:
    """
    Load conversation test data from a CSV file with columns: Conversation_ID, Turn_Number, User_Message, Expected_Response
    
    Args:
        csv_file_path: Path to the CSV file
    
    Returns:
        Dictionary mapping conversation_id to list of turns (ordered by Turn_Number)
    """
    if not os.path.exists(csv_file_path):
        raise FileNotFoundError(f"CSV file not found: {csv_file_path}")
    
    # Read CSV file
    df = pd.read_csv(csv_file_path)
    
    # Validate required columns
    required_columns = ["Conversation_ID", "Turn_Number", "User_Message", "Expected_Response"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV file missing required columns: {missing_columns}")
    
    # Group by Conversation_ID and sort by Turn_Number
    conversations = defaultdict(list)
    
    for _, row in df.iterrows():
        conv_id = str(row["Conversation_ID"])
        turn_num = int(row["Turn_Number"])
        user_message = str(row["User_Message"])
        expected_response = str(row["Expected_Response"])
        
        conversations[conv_id].append({
            "turn_number": turn_num,
            "user_message": user_message,
            "expected_response": expected_response,
        })
    
    # Sort turns by turn_number within each conversation
    for conv_id in conversations:
        conversations[conv_id].sort(key=lambda x: x["turn_number"])
    
    return dict(conversations)


# Default CSV file path - will be overridden by CLI args if provided
default_csv_file_path = "evals/conversation_test_data.csv"


def call_conversation_agent(
    conversation_history: List[Union[HumanMessage, AIMessage]], 
    user_message: str,
    profile: Dict[str, Any],
    access_token: str,
    exclude_fields: List[str] = None
) -> tuple[str, List[Union[HumanMessage, AIMessage]]]:
    """
    Function to call your agent for one conversation turn using Adopt API with conversation history.
    
    Args:
        conversation_history: List of previous messages in the conversation
        user_message: The current user message for this turn
        profile: Adopt profile configuration
        access_token: Authentication token
        exclude_fields: List of field names to exclude from the response
    
    Returns:
        Tuple of (response_data, updated_conversation_history)
    """
    try:
        # Add current user message to history
        updated_history = conversation_history + [HumanMessage(content=user_message)]
        
        # Call run_action with full conversation history
        response = run_action(updated_history, profile, access_token)
        
        # Parse the response if it's a string representation of a list
        try:
            # Try to parse the response as a Python literal (list/dict)
            parsed_response = ast.literal_eval(response)
            
            # Apply field filtering if exclude_fields is provided
            if exclude_fields:
                parsed_response = filter_json_fields(parsed_response, exclude_fields)
            
            # If it's a list with dict elements, extract and combine header, data, and footer
            if isinstance(parsed_response, list) and len(parsed_response) > 0:
                first_item = parsed_response[0]
                if isinstance(first_item, dict):
                    # Initialize parts of the response
                    response_parts = []
                    
                    # Add header_message if present
                    if 'header_message' in first_item and first_item['header_message']:
                        response_parts.append(first_item['header_message'])
                    
                    # Add data field
                    if 'data' in first_item:
                        data_field = first_item['data']
                        
                        # If data field is a list of dicts, convert to readable string
                        if isinstance(data_field, list):
                            data_strings = []
                            for item in data_field:
                                if isinstance(item, dict):
                                    # Convert dict to readable key-value pairs
                                    item_str = ', '.join([f"{k}: {v}" for k, v in item.items()])
                                    data_strings.append(item_str)
                                else:
                                    data_strings.append(str(item))
                            response_parts.append('\n'.join(data_strings))
                        else:
                            response_parts.append(str(data_field))
                    
                    # Add footer_message if present
                    if 'footer_message' in first_item and first_item['footer_message']:
                        response_parts.append(first_item['footer_message'])
                    
                    # Combine all parts with double newlines for readability
                    response_data = '\n\n'.join(response_parts)
                else:
                    response_data = response
            else:
                response_data = response
        except (ValueError, SyntaxError):
            # If parsing fails, use the original response
            response_data = response
        
        # Add agent response to conversation history
        final_history = updated_history + [AIMessage(content=response_data)]
        
        return response_data, final_history
    
    except Exception as e:
        # Return error information and still update history
        error_response = f"Error: {str(e)}"
        final_history = updated_history + [AIMessage(content=error_response)]
        return error_response, final_history


def process_conversation_for_maxim(
    conversation_id: str,
    turns: List[Dict],
    profile: Dict[str, Any],
    access_token: str,
    exclude_fields: List[str] = None
) -> List[Dict]:
    """
    Process a single conversation turn by turn, maintaining history.
    
    Args:
        conversation_id: ID of the conversation
        turns: List of conversation turns ordered by turn_number
        profile: Adopt profile configuration
        access_token: Authentication token
        exclude_fields: List of field names to exclude from response
    
    Returns:
        List of test data dictionaries for Maxim (one per turn)
    """
    conversation_history = []
    test_data = []
    
    # Process each turn sequentially
    for turn in turns:
        user_message = turn["user_message"]
        expected_response = turn["expected_response"]
        
        # Call agent with conversation history
        actual_response, conversation_history = call_conversation_agent(
            conversation_history,
            user_message,
            profile,
            access_token,
            exclude_fields
        )
        
        # Create test data entry for Maxim
        test_data.append({
            "input": user_message,
            "expected_output": expected_response,
            "context": f"Conversation_ID: {conversation_id}, Turn: {turn['turn_number']}, Previous turns: {len(conversation_history) - 2}",
            "conversation_id": conversation_id,
            "turn_number": turn["turn_number"],
        })
    
    return test_data


def fetch_test_run_entries(test_run_id: str, workspace_id: str, api_key: str):
    """Fetch individual test run entries from Maxim API"""
    url = "https://api.getmaxim.ai/v1/test-runs/entries"
    
    headers = {
        "x-maxim-api-key": api_key
    }
    
    params = {
        "workspaceId": workspace_id,
        "id": test_run_id
    }
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Failed to fetch test run entries: {e}")
        return None


def save_results_to_csv(maxim_result):
    """Save evaluation results to CSV file"""
    import csv
    from datetime import datetime
    
    # Generate timestamp for unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"evals/conversation_evaluation_results_{timestamp}.csv"
    
    # Extract test run ID from the result link
    # Link format: https://app.getmaxim.ai/workspace/{workspace_id}/testrun/{test_run_id}
    result_link = maxim_result.test_run_result.link
    test_run_id = result_link.split('/')[-1]
    
    print(f"\nFetching detailed test run entries for test run ID: {test_run_id}")
    
    # Fetch detailed entries from Maxim API
    entries_response = fetch_test_run_entries(
        test_run_id=test_run_id,
        workspace_id=adopt_env.MAXIM_WORKSPACE_ID,
        api_key=adopt_env.MAXIM_API_KEY
    )
    
    if not entries_response or 'data' not in entries_response:
        print("Failed to fetch test run entries from API")
        return
    
    entries = entries_response['data']['entries']
    
    # Prepare CSV data
    csv_data = []
    
    for entry in entries:
        # Extract input, output, and expected output
        input_text = entry['input']['payload']
        actual_output = entry['output']['payload']
        expected_output = entry['expectedOutput']['payload']
        
        # Extract conversation context if available
        context = entry.get('context', {}).get('payload', '')
        conversation_id = ''
        turn_number = ''
        if context:
            # Try to extract conversation_id and turn_number from context
            try:
                if 'Conversation_ID:' in context:
                    parts = context.split(',')
                    for part in parts:
                        if 'Conversation_ID:' in part:
                            conversation_id = part.split(':')[1].strip()
                        elif 'Turn:' in part:
                            turn_number = part.split(':')[1].strip()
            except:
                pass
        
        # Extract individual evaluator scores
        stats = entry.get('stats', {})
        overall_results = stats.get('overallEvaluatorMeanResult', [])
        pass_fail_results = stats.get('overallPassFailResult', [])
        
        # Find Bias score
        bias_score = 0
        for result in overall_results:
            if result['name'] == 'Bias':
                bias_score = result['value']
                break
        
        # Find Similarity pass/fail
        similarity = "no"
        for result in pass_fail_results:
            if result['name'] == 'Ragas Answer Semantic Similarity':
                similarity = "yes" if result['value']['pass'] else "no"
                break
        
        # Escape newlines in actual output to match expected output format
        actual_output = actual_output.replace('\n', '\\n')
        
        csv_data.append({
            'conversation_id': conversation_id,
            'turn_number': turn_number,
            'input': input_text,
            'expected_output': expected_output,
            'actual_output': actual_output,
            'bias': bias_score,
            'similarity': similarity
        })
    
    # Write to CSV file
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['conversation_id', 'turn_number', 'input', 'expected_output', 'actual_output', 'bias', 'similarity']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(csv_data)
        
        print(f"\n{'='*50}")
        print("RESULTS SAVED TO CSV")
        print(f"{'='*50}")
        print(f"Results saved to: {csv_filename}")
        print(f"Total records: {len(csv_data)}")
        
    except Exception as e:
        print(f"Failed to save results to CSV: {e}")


def main():
    """Main function to run conversation evaluations"""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Run conversation evaluations for AdoptXchange using Maxim",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default CSV and no field exclusion
  python conversation_evals.py
  
  # Exclude specific fields from response
  python conversation_evals.py --exclude-fields header_message,footer_message
  
  # Use custom CSV file with field exclusion
  python conversation_evals.py --csv-file path/to/conversations.csv --exclude-fields id,timestamp
        """
    )
    
    parser.add_argument(
        '--csv-file',
        type=str,
        default=default_csv_file_path,
        help=f'Path to the CSV file with conversation test data (default: {default_csv_file_path})'
    )
    
    parser.add_argument(
        '--exclude-fields',
        type=str,
        default='',
        help='Comma-separated list of field names to exclude from response (e.g., header_message,footer_message,id)'
    )
    
    args = parser.parse_args()
    
    # Parse exclude fields from comma-separated string
    exclude_fields = [field.strip() for field in args.exclude_fields.split(',') if field.strip()]
    
    # Load conversation test data from specified CSV file
    conversations = load_conversation_data_from_csv(args.csv_file)
    
    # Check for MAXIM API key
    if not adopt_env.MAXIM_API_KEY:
        raise ValueError("MAXIM_API_KEY environment variable is required")
    
    if not adopt_env.MAXIM_WORKSPACE_ID:
        raise ValueError("MAXIM_WORKSPACE_ID environment variable is required")
    
    print("Starting conversation evaluation process...")
    print(f"CSV file: {args.csv_file}")
    print(f"Loaded {len(conversations)} conversations from CSV")
    
    # Count total turns
    total_turns = sum(len(turns) for turns in conversations.values())
    print(f"Total conversation turns: {total_turns}")
    
    if exclude_fields:
        print(f"Excluding fields from response: {', '.join(exclude_fields)}")
    else:
        print("No field exclusion applied")
    
    # Load the adopt profile configuration once
    profile = load_adopt_profile()
    
    # Get authentication token once for all conversations
    print("Getting authentication token...")
    access_token = get_auth_token()
    print("Authentication token obtained successfully")
    
    try:
        # Process all conversations and collect test data for Maxim
        all_test_data = []
        
        for conv_id, turns in conversations.items():
            print(f"\nProcessing conversation {conv_id} ({len(turns)} turns)...")
            test_data = process_conversation_for_maxim(
                conv_id,
                turns,
                profile,
                access_token,
                exclude_fields
            )
            all_test_data.extend(test_data)
        
        print(f"\nTotal test cases prepared: {len(all_test_data)}")
        
        # Create wrapper function for Maxim
        def call_conversation_agent_with_profile(data):
            # For Maxim, we need to simulate the conversation turn
            # Extract conversation_id and turn_number from context
            context = data.get("context", "")
            conv_id = data.get("conversation_id", "")
            turn_num = data.get("turn_number", 0)
            
            # Find the conversation and process up to this turn
            if conv_id in conversations:
                turns = conversations[conv_id]
                # Process conversation up to this turn (maintaining history)
                conversation_history = []
                for turn in turns:
                    if turn["turn_number"] <= turn_num:
                        user_msg = turn["user_message"]
                        response, conversation_history = call_conversation_agent(
                            conversation_history,
                            user_msg,
                            profile,
                            access_token,
                            exclude_fields
                        )
                        if turn["turn_number"] == turn_num:
                            # This is the turn we need to return
                            return YieldedOutput(
                                data=response,
                                retrieved_context_to_evaluate=data.get("context", ""),
                            )
            
            # Fallback
            return YieldedOutput(
                data="Error: Could not process conversation turn",
                retrieved_context_to_evaluate=data.get("context", ""),
            )
        
        # Create a simpler approach: process conversations first, then send to Maxim
        # We'll create test data entries where each entry represents one turn
        # but we need to process conversations first to get actual responses
        
        # Process all conversations first to get actual responses
        processed_conversations = {}
        for conv_id, turns in conversations.items():
            conversation_history = []
            processed_turns = []
            for turn in turns:
                user_message = turn["user_message"]
                expected_response = turn["expected_response"]
                
                # Call agent with conversation history
                actual_response, conversation_history = call_conversation_agent(
                    conversation_history,
                    user_message,
                    profile,
                    access_token,
                    exclude_fields
                )
                
                processed_turns.append({
                    "user_message": user_message,
                    "expected_response": expected_response,
                    "actual_response": actual_response,
                    "turn_number": turn["turn_number"],
                })
            
            processed_conversations[conv_id] = processed_turns
        
        # Now create test data for Maxim from processed conversations
        maxim_test_data = []
        for conv_id, processed_turns in processed_conversations.items():
            for turn_data in processed_turns:
                maxim_test_data.append({
                    "input": turn_data["user_message"],
                    "expected_output": turn_data["expected_response"],
                    "context": f"Conversation_ID: {conv_id}, Turn: {turn_data['turn_number']}",
                })
        
        # Create wrapper that returns pre-computed responses
        def return_precomputed_response(data):
            # Find the matching response from processed conversations
            context = data.get("context", "")
            conv_id = ""
            turn_num = 0
            
            # Extract conversation_id and turn_number from context
            if "Conversation_ID:" in context:
                parts = context.split(",")
                for part in parts:
                    if "Conversation_ID:" in part:
                        conv_id = part.split(":")[1].strip()
                    elif "Turn:" in part:
                        turn_num = int(part.split(":")[1].strip())
            
            if conv_id in processed_conversations:
                for turn_data in processed_conversations[conv_id]:
                    if turn_data["turn_number"] == turn_num and turn_data["user_message"] == data["input"]:
                        return YieldedOutput(
                            data=turn_data["actual_response"],
                            retrieved_context_to_evaluate=data.get("context", ""),
                        )
            
            return YieldedOutput(
                data="Error: Response not found",
                retrieved_context_to_evaluate=data.get("context", ""),
            )
        
        result = (
            maxim_client.create_test_run(
                name="Conversation Evaluation Test", in_workspace_id=adopt_env.MAXIM_WORKSPACE_ID
            )
            .with_data_structure(
                {
                    "input": "INPUT",
                    "expected_output": "EXPECTED_OUTPUT",
                    "context": "CONTEXT_TO_EVALUATE",
                }
            )
            .with_data(maxim_test_data)
            .with_evaluators("Bias", "Ragas Answer Semantic Similarity")
            .yields_output(return_precomputed_response)
            .run()
        )
        print(f"Maxim test run completed! View results: {result}")
        
        # Extract results and save to CSV
        save_results_to_csv(result)
        
    except Exception as e:
        print(f"Failed to run Maxim evaluation: {e}")
        import traceback
        traceback.print_exc()
    
    print("Conversation evaluation process completed.")


if __name__ == "__main__":
    main()

