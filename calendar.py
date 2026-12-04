
import calendar
from colorama import Fore, Style, init


# Initialize Colorama for cross-platform terminal color support.
init(autoreset=True)


class ColoredCalendar:
    """Display a formatted monthly calendar with colored weekdays and weekends."""

    WEEKDAY_COLOR = Fore.YELLOW
    WEEKEND_COLOR = Fore.RED
    HEADER_COLOR = Fore.GREEN + Style.BRIGHT

    def __init__(self, year: int, month: int) -> None:
        """
        Initialize the calendar.

        Args:
            year: Calendar year.
            month: Calendar month (1-12).

        Raises:
            ValueError: If the year or month is invalid.
        """
        if not isinstance(year, int) or isinstance(year, bool) or year < 1:
            raise ValueError("Year must be a positive integer.")

        if not isinstance(month, int) or isinstance(month, bool):
            raise ValueError("Month must be an integer.")

        if not 1 <= month <= 12:
            raise ValueError("Month must be between 1 and 12.")

        self.year = year
        self.month = month

        self.calendar = calendar.Calendar(firstweekday=calendar.MONDAY)

    def display(self) -> None:
        """Print the colored monthly calendar."""
        month_name = calendar.month_name[self.month]

        print()
        print(self.HEADER_COLOR + f"{month_name} {self.year}".center(28))
        print()

        # Print weekday headings.
        weekdays = calendar.day_abbr
        weekday_header = " ".join(
            f"{self.WEEKDAY_COLOR}{day:>3}{Style.RESET_ALL}"
            for day in weekdays
        )
        print(weekday_header)

        # Generate and print the calendar weeks.
        for week in self.calendar.monthdayscalendar(
            self.year, self.month
        ):
            formatted_days = []

            for weekday, day in enumerate(week):
                if day == 0:
                    formatted_days.append("   ")
                    continue

                color = (
                    self.WEEKEND_COLOR
                    if weekday >= 5
                    else self.WEEKDAY_COLOR
                )

                formatted_days.append(
                    f"{color}{day:3}{Style.RESET_ALL}"
                )

            print(" ".join(formatted_days))

        print()


def main() -> None:
    """Application entry point."""
    year = 2024
    month = 5

    monthly_calendar = ColoredCalendar(year, month)
    monthly_calendar.display()


if __name__ == "__main__":
    main()
