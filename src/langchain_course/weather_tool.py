import json
from json import JSONDecodeError
from typing import Any, Dict
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from langchain_core.tools import Tool

# Open-Meteo 使用两个接口：先把城市名转换为经纬度，再查询该坐标的天气。
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _fetch_json(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """发送 HTTP GET 请求，并把 JSON 响应转换成 Python 字典。"""
    # urlencode 会安全处理城市名中的空格、逗号和非英文字符。
    request_url = f"{url}?{urlencode(params)}"
    request = Request(
        request_url,
        headers={"User-Agent": "langchain-course/0.1"},
    )

    try:
        with urlopen(request, timeout=10) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, JSONDecodeError) as error:
        raise RuntimeError(f"Weather service request failed: {error}") from error


def _weather_description(code: int) -> str:
    """把 Open-Meteo 的 WMO 天气代码转换成模型容易理解的文字。"""
    descriptions = {
        0: "clear sky",
        1: "mainly clear",
        2: "partly cloudy",
        3: "overcast",
        45: "fog",
        48: "depositing rime fog",
        51: "light drizzle",
        53: "moderate drizzle",
        55: "dense drizzle",
        56: "light freezing drizzle",
        57: "dense freezing drizzle",
        61: "slight rain",
        63: "moderate rain",
        65: "heavy rain",
        66: "light freezing rain",
        67: "heavy freezing rain",
        71: "slight snowfall",
        73: "moderate snowfall",
        75: "heavy snowfall",
        77: "snow grains",
        80: "slight rain showers",
        81: "moderate rain showers",
        82: "violent rain showers",
        85: "slight snow showers",
        86: "heavy snow showers",
        95: "thunderstorm",
        96: "thunderstorm with slight hail",
        99: "thunderstorm with heavy hail",
    }
    return descriptions.get(code, f"unknown weather code {code}")


def get_current_weather(city: str) -> str:
    """Return current weather data for a city using the Open-Meteo API."""
    city = city.strip()
    if not city:
        return "A city name is required."

    try:
        # 第一步：城市名可能重名，所以先查询最匹配的地点和经纬度。
        location_data = _fetch_json(
            GEOCODING_URL,
            {
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json",
            },
        )
        locations = location_data.get("results", [])
        if not locations:
            return f"No location matching '{city}' was found."

        location = locations[0]
        # 第二步：使用经纬度请求当前温度、湿度、降水、风速等数据。
        weather_data = _fetch_json(
            FORECAST_URL,
            {
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,precipitation,weather_code,"
                    "wind_speed_10m"
                ),
                "timezone": "auto",
            },
        )
    except (RuntimeError, KeyError) as error:
        # Tool 返回错误文字而不是让程序崩溃，模型可以把错误解释给用户。
        return str(error)

    # API 返回数值和单位两个字典；这里把它们组合成稳定、清楚的结构。
    current = weather_data["current"]
    units = weather_data["current_units"]
    location_name = ", ".join(
        part
        for part in (
            location.get("name"),
            location.get("admin1"),
            location.get("country"),
        )
        if part
    )

    result = {
        "location": location_name,
        "observed_at": current["time"],
        "timezone": weather_data["timezone"],
        "conditions": _weather_description(current["weather_code"]),
        "temperature": f"{current['temperature_2m']} {units['temperature_2m']}",
        "feels_like": (
            f"{current['apparent_temperature']} " f"{units['apparent_temperature']}"
        ),
        "humidity": (
            f"{current['relative_humidity_2m']} " f"{units['relative_humidity_2m']}"
        ),
        "precipitation": (f"{current['precipitation']} {units['precipitation']}"),
        "wind_speed": (f"{current['wind_speed_10m']} {units['wind_speed_10m']}"),
    }
    # Tool 用 JSON 字符串返回数据，方便 ChatOpenAI 准确读取各字段。
    return json.dumps(result, ensure_ascii=False)


# Tool 把普通 Python 函数包装成 Agent 能识别的工具。
# name 和 description 会发送给模型；func 才是真正被 Python 执行的函数。
weather_tool = Tool(
    name="get_current_weather",
    func=get_current_weather,
    description=(
        "Get current weather conditions for a city. The input must be a city "
        "name, optionally followed by a state or country for disambiguation."
    ),
)
