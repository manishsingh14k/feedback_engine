import unicodedata

def sanitize_text(text: str) -> str:
    """
    Sanitizes text by removing emojis and ensuring it is clean, valid UTF-8.
    Accented characters and other language characters are preserved, but symbols
    classified as emojis/pictographs are stripped.
    """
    if not text:
        return ""
    
    cleaned = []
    for char in text:
        # unicodedata.category returns:
        # 'So' -> Symbol, other (most emojis, symbols)
        # 'Cn' -> Other, not assigned
        # 'Cc' -> Other, control (like backspaces, except newlines and tabs)
        cat = unicodedata.category(char)
        cp = ord(char)
        
        # Keep spaces, tabs, and newlines explicitly
        if char in ('\n', '\r', '\t'):
            cleaned.append(char)
            continue
            
        # Strip control characters, unassigned, and emoji symbols
        if cat in ('Cc', 'Cn', 'So'):
            continue
            
        # Filter emoji ranges in case they are not caught by 'So'
        # Emoticons: 1F600–1F64F
        # Misc Symbols and Pictographs: 1F300–1F5FF
        # Transport and Map Symbols: 1F680–1F6FF
        # Supplemental Symbols and Pictographs: 1F900–1F9FF
        # Symbols and Pictographs Extended-A: 1FA70–1FAFF
        # Dingbats: 2700–27BF
        # Misc Symbols: 2600–26FF
        if (0x1F300 <= cp <= 0x1F9FF) or (0x1FA70 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF):
            continue
            
        cleaned.append(char)
        
    return "".join(cleaned).strip()

def format_video_url(video_id: str) -> str:
    """
    Formats a YouTube video ID into a canonical YouTube watch URL.
    """
    if not video_id:
        return ""
    return f"https://www.youtube.com/watch?v={video_id.strip()}"
