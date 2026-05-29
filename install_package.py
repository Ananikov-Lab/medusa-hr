#!/usr/bin/env python3
"""
MEDUSA Package Installation Script

This script manages the permanent installation of medusa-hr package
by creating or removing .pth files in Python's site-packages directory.
"""

import argparse
import os
import site
import sys
from pathlib import Path
from typing import List, Optional


def _get_site_packages_dirs() -> List[Path]:
    """
    Get all site-packages directories for the current Python environment.
    
    Returns:
        List of Path objects pointing to site-packages directories
    """
    site_packages = []
    
    # Get user site-packages directory
    user_site = site.getusersitepackages()
    if user_site:
        site_packages.append(Path(user_site))
    
    # Get global site-packages directories
    global_sites = site.getsitepackages()
    for site_dir in global_sites:
        site_packages.append(Path(site_dir))
    
    return site_packages


def _find_writable_site_packages() -> Optional[Path]:
    """
    Find the first writable site-packages directory.
    
    Returns:
        Path to writable site-packages directory or None if none found
    """
    site_packages = _get_site_packages_dirs()
    
    for site_dir in site_packages:
        try:
            # Ensure the directory exists
            site_dir.mkdir(parents=True, exist_ok=True)
            
            # Test if we can write to it
            test_file = site_dir / "medusa_test_write.tmp"
            test_file.touch()
            test_file.unlink()
            
            return site_dir
        except (PermissionError, OSError):
            continue
    
    return None


def _get_medusa_path() -> Path:
    """
    Get the absolute path to the medusa-hr directory.
    
    Returns:
        Path object pointing to medusa-hr directory
    """
    # Get the directory containing this script
    script_dir = Path(__file__).parent.absolute()
    return script_dir


def _get_pth_file_path(site_packages_dir: Path) -> Path:
    """
    Get the path to the medusa .pth file.
    
    Args:
        site_packages_dir: Path to site-packages directory
        
    Returns:
        Path to the .pth file
    """
    return site_packages_dir / "medusa-hr.pth"


def install_package() -> bool:
    """
    Install medusa-hr package by creating a .pth file.
    
    Returns:
        True if installation was successful, False otherwise
    """
    print("Installing medusa-hr package...")
    
    # Find writable site-packages directory
    site_packages_dir = _find_writable_site_packages()
    if not site_packages_dir:
        print("Error: Could not find a writable site-packages directory.")
        print("Try running with elevated privileges or in a virtual environment.")
        return False
    
    # Get medusa path
    medusa_path = _get_medusa_path()
    
    # Create .pth file
    pth_file = _get_pth_file_path(site_packages_dir)
    
    try:
        with open(pth_file, 'w') as f:
            f.write(f"{medusa_path}\n")
        
        print(f"✓ Successfully created .pth file: {pth_file}")
        print(f"✓ Added path: {medusa_path}")
        print(f"✓ medusa-hr is now permanently available in Python")
        
        return True
        
    except (PermissionError, OSError) as e:
        print(f"Error: Could not create .pth file: {e}")
        return False


def uninstall_package() -> bool:
    """
    Uninstall medusa-hr package by removing .pth files.
    
    Returns:
        True if uninstallation was successful, False otherwise
    """
    print("Uninstalling medusa-hr package...")
    
    site_packages_dirs = _get_site_packages_dirs()
    removed_files = []
    
    for site_dir in site_packages_dirs:
        pth_file = _get_pth_file_path(site_dir)
        if pth_file.exists():
            try:
                pth_file.unlink()
                removed_files.append(pth_file)
                print(f"✓ Removed .pth file: {pth_file}")
            except (PermissionError, OSError) as e:
                print(f"Error: Could not remove {pth_file}: {e}")
                return False
    
    if removed_files:
        print(f"✓ Successfully uninstalled medusa-hr package")
        print(f"✓ Removed {len(removed_files)} .pth file(s)")
    else:
        print("No medusa-hr .pth files found to remove")
    
    return True


def check_installation() -> bool:
    """
    Check if medusa-hr package is currently installed.
    
    Returns:
        True if package is installed, False otherwise
    """
    print("Checking medusa-hr installation status...")
    
    site_packages_dirs = _get_site_packages_dirs()
    found_files = []
    
    for site_dir in site_packages_dirs:
        pth_file = _get_pth_file_path(site_dir)
        if pth_file.exists():
            found_files.append(pth_file)
            print(f"✓ Found .pth file: {pth_file}")
            
            # Read and display the contents
            try:
                with open(pth_file, 'r') as f:
                    content = f.read().strip()
                    print(f"  Path: {content}")
            except (PermissionError, OSError) as e:
                print(f"  Error reading file: {e}")
    
    if found_files:
        print(f"\n✓ medusa-hr is installed ({len(found_files)} .pth file(s) found)")
        
        # Test if we can actually import the package
        try:
            import mass_automation
            print("✓ Package can be imported successfully")
            return True
        except ImportError as e:
            print(f"✗ Package found but cannot be imported: {e}")
            return False
    else:
        print("\n✗ medusa-hr is not installed")
        return False


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="MEDUSA Package Installation Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python install_package.py install    # Install medusa-hr package
  python install_package.py uninstall  # Uninstall medusa-hr package
  python install_package.py check      # Check installation status
        """
    )
    
    parser.add_argument(
        "action",
        choices=["install", "uninstall", "check"],
        help="Action to perform: install, uninstall, or check"
    )
    
    return parser.parse_args()


def main() -> None:
    """Main function to handle package installation management."""
    args = parse_arguments()
    
    print("=" * 60)
    print("MEDUSA PACKAGE INSTALLATION MANAGER")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print()
    
    success = True
    
    if args.action == "install":
        success = install_package()
    elif args.action == "uninstall":
        success = uninstall_package()
    elif args.action == "check":
        success = check_installation()
    
    print()
    if success:
        print("✓ Operation completed successfully")
        if args.action == "install":
            print("\nYou can now import medusa-hr modules from anywhere:")
            print("  python -c 'import mass_automation; print(\"Success!\")'")
    else:
        print("✗ Operation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
