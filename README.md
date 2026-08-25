# 📅 AI Social Media Scheduler & Caption Generator

An AI-powered social media content planning prototype developed during my **SafeX Solutions Summer Internship — Week 3**.

The system generates a **7-day social media campaign** for an online tutoring platform, including platform-specific captions, hashtags, image-generation prompts, optimal posting times, character-limit auditing, interactive editing, and export functionality.

## 🎯 Business Problem

Online tutoring platforms often spend significant time creating platform-specific social media content manually.

This can result in:

- High content creation effort
- Inconsistent posting schedules
- Platform-specific formatting issues
- Character-limit violations
- Difficulty maintaining a consistent content strategy

## 💡 Solution

The **AI Social Media Scheduler & Caption Generator** automates the content-planning workflow by generating a structured 7-day campaign based on:

- Target company
- Target audience
- Content topics
- Tone of voice
- Target social media platforms

## 🚀 Key Features

- 📅 7-day social media calendar generation
- ✍️ Platform-specific caption generation
- 🎭 Multiple tones: Professional, Friendly, Motivational, Promotional
- #️⃣ Topic-based hashtag generation
- 🎨 DALL-E / Midjourney-ready image prompts
- 🔍 Automated character-limit auditing
- ⏰ Recommended posting times
- ✏️ Interactive caption editing
- 📥 CSV and JSON calendar export
- 🚀 Simulated publishing queue
- 🔌 Social media API integration proposal
- 🧪 Automated unit testing with pytest

## 🌐 Supported Platforms

| Platform | Character Limit |
|---|---:|
| LinkedIn | 3,000 |
| Instagram | 2,200 |
| Facebook | 5,000 |
| X (Twitter) | 280 |

## 🏗️ Project Architecture

```text
Campaign Input
      ↓
Content Generation Engine
      ↓
Platform-Specific Formatting
      ↓
Hashtag & Posting-Time Generation
      ↓
Image Prompt Generation
      ↓
Character Limit Audit
      ↓
Interactive Streamlit Dashboard
      ↓
CSV / JSON Export
      ↓
Publishing Queue Proposal