from typing import Any

import chitchat_dataset as ccc
import pandas as pd


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    dataset = ccc.Dataset()
    records: list[dict[str, Any]] = []
    all_msg_texts: list[str] = []

    for convo_id in list(dataset.keys()):
        convo = dataset[convo_id]
        texts: list[str] = []
        senders: set[str] = set()
        message_count = 0

        for message_group in convo['messages']:
            for msg in message_group:
                text = msg['text']
                texts.append(text)
                senders.add(msg['sender'])
                message_count += 1
                all_msg_texts.append(text)

        prompt = convo.get('prompt', '').strip() or 'NO_PROMPT'
        records.append({
            'convo_id': convo_id,
            '_gt_prompt': prompt,
            'chat_text': ' '.join(texts),
            'num_messages': message_count,
            'num_users': len(senders),
        })

    return pd.DataFrame(records), all_msg_texts
