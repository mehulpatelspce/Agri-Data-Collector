import os
import pandas as pd
import json
import random
import argparse

def generate_qa_pairs(row):
    """
    Generate conversational QA pairs for a single merged row of weather/soil data.
    """
    date = row['date']
    taluka = row['taluka']
    
    # Extract weather parameters
    t_max = f"{row['temperature_2m_max']:.1f}°C" if not pd.isna(row['temperature_2m_max']) else None
    t_min = f"{row['temperature_2m_min']:.1f}°C" if not pd.isna(row['temperature_2m_min']) else None
    t_mean = f"{row['temperature_2m_mean']:.1f}°C" if not pd.isna(row['temperature_2m_mean']) else None
    
    precip = row['precipitation_sum'] if not pd.isna(row['precipitation_sum']) else 0.0
    rain = row['rain_sum'] if not pd.isna(row['rain_sum']) else 0.0
    
    soil_temp = f"{row['soil_temperature_0_to_7cm_mean']:.1f}°C" if not pd.isna(row['soil_temperature_0_to_7cm_mean']) else None
    soil_moist = f"{row['soil_moisture_0_to_7cm_mean']:.3f} m³/m³" if not pd.isna(row['soil_moisture_0_to_7cm_mean']) else None
    
    # NASA variables
    gw_top = f"{row['GWETTOP']:.2f}" if 'GWETTOP' in row and not pd.isna(row['GWETTOP']) else None
    gw_root = f"{row['GWETROOT']:.2f}" if 'GWETROOT' in row and not pd.isna(row['GWETROOT']) else None
    
    rh_max = f"{row['relative_humidity_2m_max']:.0f}%" if not pd.isna(row['relative_humidity_2m_max']) else None
    rh_min = f"{row['relative_humidity_2m_min']:.0f}%" if not pd.isna(row['relative_humidity_2m_min']) else None
    
    qa_list = []
    
    # 1. General daily summary QA
    summary_parts = [
        f"In {taluka} taluka, Mehsana, on {date}:",
    ]
    if t_mean:
        summary_parts.append(f"the mean temperature was {t_mean} (max {t_max}, min {t_min}).")
    if precip > 0:
        summary_parts.append(f"Precipitation of {precip:.1f} mm was recorded.")
    else:
        summary_parts.append("No precipitation was recorded.")
    if soil_moist:
        summary_parts.append(f"The surface soil temperature averaged {soil_temp} with a moisture content of {soil_moist}.")
    if gw_top:
        summary_parts.append(f"NASA satellite wetness indexes were {gw_top} (surface) and {gw_root} (root zone).")
        
    summary_text = " ".join(summary_parts)
    
    qa_list.append({
        "instruction": f"Provide a daily agricultural and weather summary for {taluka} taluka on {date}.",
        "response": summary_text
    })
    
    # 2. Temperature QA
    if t_max and t_min:
        qa_list.append({
            "instruction": f"What were the temperature ranges in {taluka} on {date}?",
            "response": f"On {date}, the temperature in {taluka} ranged from a minimum of {t_min} to a maximum of {t_max}, with a daily mean temperature of {t_mean}."
        })
        
    # 3. Soil Moisture & Conditions QA
    if soil_moist:
        response_soil = f"The mean soil temperature was {soil_temp} and the volumetric soil moisture was {soil_moist}."
        if gw_top:
            response_soil += f" The surface soil wetness index was {gw_top} and the root zone wetness index was {gw_root}."
        qa_list.append({
            "instruction": f"Tell me about the soil conditions in {taluka} on {date}.",
            "response": response_soil
        })
        
    # 4. Rain / Precipitation QA
    if precip > 0:
        qa_list.append({
            "instruction": f"Did it rain in {taluka} on {date}?",
            "response": f"Yes, {taluka} taluka recorded a total precipitation of {precip:.1f} mm on {date}."
        })
    else:
        qa_list.append({
            "instruction": f"Was there any rainfall in {taluka} on {date}?",
            "response": f"No, there was no rainfall recorded in {taluka} on {date}."
        })
        
    # 5. Humidity QA
    if rh_max and rh_min:
        qa_list.append({
            "instruction": f"What was the humidity in {taluka} on {date}?",
            "response": f"The relative humidity in {taluka} on {date} fluctuated between a minimum of {rh_min} and a maximum of {rh_max}."
        })
        
    return qa_list

def main():
    parser = argparse.ArgumentParser(description="Preprocess Mehsana agricultural weather data for LLM training")
    parser.add_argument("--limit_records", type=int, default=1500, help="Number of daily records to sample (limits training size)")
    parser.add_argument("--output_file", type=str, default="qa_dataset.jsonl", help="Output JSONL dataset name")
    args = parser.parse_args()
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(base_dir), "mehsana_agri_data")
    
    weather_csv = os.path.join(data_dir, "mehsana_weather_daily.csv")
    nasa_csv = os.path.join(data_dir, "mehsana_nasa_power.csv")
    output_path = os.path.join(base_dir, args.output_file)
    
    print(f"Reading Open-Meteo weather data: {weather_csv}")
    df_weather = pd.read_csv(weather_csv)
    
    print(f"Reading NASA POWER weather data: {nasa_csv}")
    df_nasa = pd.read_csv(nasa_csv)
    
    # Rename columns to avoid collision before merge
    # Keep key columns: date, taluka
    # Merge NASA data variables
    nasa_cols = ['date', 'taluka', 'GWETTOP', 'GWETROOT', 'EVPTRNS']
    df_nasa_sub = df_nasa[nasa_cols] if all(c in df_nasa.columns for c in nasa_cols) else df_nasa
    
    print("Merging datasets...")
    df_merged = pd.merge(df_weather, df_nasa_sub, on=['date', 'taluka'], how='left')
    
    print(f"Total merged records: {len(df_merged)}")
    
    # Sample records if limit is specified
    if args.limit_records and args.limit_records < len(df_merged):
        print(f"Subsampling dataset to {args.limit_records} daily records...")
        # To maintain distribution, we sample randomly
        df_sampled = df_merged.sample(n=args.limit_records, random_state=42)
    else:
        df_sampled = df_merged
        
    # Generate QA pairs
    all_qa = []
    for _, row in df_sampled.iterrows():
        qa_pairs = generate_qa_pairs(row)
        all_qa.extend(qa_pairs)
        
    print(f"Generated {len(all_qa)} QA pairs.")
    
    # Format for training: Prompt-Response layout
    # For GPT-2 fine-tuning, we concatenate instruction and response with a special separator
    # e.g., "Instruction: ... \nResponse: ... <|endoftext|>"
    with open(output_path, "w", encoding="utf-8") as f:
        for qa in all_qa:
            # We save as jsonl with both raw fields and formatted text field
            formatted_text = f"### Instruction:\n{qa['instruction']}\n\n### Response:\n{qa['response']}"
            qa_record = {
                "instruction": qa["instruction"],
                "response": qa["response"],
                "text": formatted_text
            }
            f.write(json.dumps(qa_record) + "\n")
            
    print(f"Successfully saved dataset to {output_path}")

if __name__ == "__main__":
    main()
